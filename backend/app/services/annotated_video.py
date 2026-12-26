"""Render a complete annotated MP4 from confirmed tracked observations.

Detection and association run only on sampled frames. Low-confidence boxes remain
available to ByteTrack internally, but exported overlays use a stricter display
policy and interpolate only across short observation gaps.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Callable

import cv2

logger = logging.getLogger(__name__)

BOX_FIELDS = ("x1", "y1", "x2", "y2")
ANNOTATION_CONFIDENCE_THRESHOLD = min(
    1.0, max(0.0, float(os.getenv("VISION_ANNOTATION_CONFIDENCE", "0.35")))
)
TRACK_VISIBLE_CONFIDENCE_THRESHOLD = min(
    ANNOTATION_CONFIDENCE_THRESHOLD,
    max(0.0, float(os.getenv("VISION_TRACK_VISIBLE_CONFIDENCE", "0.10"))),
)
MIN_TRACK_OBSERVATIONS = max(1, int(os.getenv("VISION_ANNOTATION_MIN_OBSERVATIONS", "2")))
MAX_INTERPOLATION_GAP_SECONDS = max(
    0.25, float(os.getenv("VISION_ANNOTATION_MAX_GAP_SECONDS", "1.25"))
)
_TRACK_COLORS = (
    (117, 211, 173),
    (255, 184, 92),
    (178, 157, 255),
    (92, 205, 255),
    (255, 132, 170),
    (174, 226, 112),
)


def filter_renderable_tracks(
    track_history: dict[int, list[dict]],
    confidence_threshold: float = ANNOTATION_CONFIDENCE_THRESHOLD,
    minimum_observations: int = MIN_TRACK_OBSERVATIONS,
    minimum_visible_confidence: float = TRACK_VISIBLE_CONFIDENCE_THRESHOLD,
) -> dict[int, list[dict]]:
    """Keep established tracks and preserve their matched low-score observations.

    A track must contain at least one detector-confirmed observation, plus the
    configured number of matched observations overall. Once established, low
    confidence observations matched by the tracker are retained so labels do
    not flicker whenever detector confidence dips for a frame.
    """
    confirmation_threshold = min(1.0, max(0.0, float(confidence_threshold)))
    visible_threshold = min(
        confirmation_threshold,
        max(0.0, float(minimum_visible_confidence)),
    )
    minimum = max(1, int(minimum_observations))
    renderable: dict[int, list[dict]] = {}

    for track_id, observations in track_history.items():
        ordered = sorted(observations, key=lambda item: int(item["frame_number"]))
        visible = [
            dict(item)
            for item in ordered
            if not bool(item.get("predicted"))
            and float(item.get("confidence", 0.0)) >= visible_threshold
            and all(field in item for field in BOX_FIELDS)
        ]
        matched_observations = [
            item for item in visible if not bool(item.get("predicted"))
        ]
        has_confirming_detection = any(
            not bool(item.get("predicted"))
            and float(item.get("confidence", 0.0)) >= confirmation_threshold
            for item in ordered
        )
        if has_confirming_detection and len(matched_observations) >= minimum:
            renderable[int(track_id)] = visible

    # Assign visible IDs independently per object class. Internal tracking_id
    # stays globally unique for persistence and association; class_tracking_id
    # is the human-facing sequence shown on boxes and in the timeline.
    next_number_by_class: dict[tuple[str, int | str], int] = {}
    ordered_track_ids = sorted(
        renderable,
        key=lambda track_id: (
            min(int(item["frame_number"]) for item in renderable[track_id]),
            int(track_id),
        ),
    )
    for track_id in ordered_track_ids:
        first = renderable[track_id][0]
        if first.get("class_id") is not None:
            class_key = ("id", int(first["class_id"]))
        else:
            class_key = ("name", str(first.get("class_name", "object")).strip().casefold())
        next_number = next_number_by_class.get(class_key, 0) + 1
        next_number_by_class[class_key] = next_number
        for item in renderable[track_id]:
            item["class_tracking_id"] = next_number

    return renderable


def interpolate_track_boxes(
    track_history: dict[int, list[dict]],
    frame_number: int,
    cursors: dict[int, int] | None = None,
    max_gap_frames: int | None = None,
) -> list[dict]:
    """Return boxes for one source frame, interpolated between sampled detections."""
    if cursors is None:
        cursors = {}
    visible: list[dict] = []

    for track_id, observations in track_history.items():
        if not observations:
            continue
        cursor = min(cursors.get(track_id, 0), len(observations) - 1)

        while (
            cursor + 1 < len(observations)
            and frame_number > int(observations[cursor + 1]["frame_number"])
        ):
            cursor += 1
        cursors[track_id] = cursor

        left = observations[cursor]
        if len(observations) == 1:
            if frame_number == int(left["frame_number"]):
                item = dict(left)
                item["tracking_id"] = track_id
                visible.append(item)
            continue

        if cursor + 1 >= len(observations):
            if frame_number == int(left["frame_number"]):
                item = dict(left)
                item["tracking_id"] = track_id
                visible.append(item)
            continue

        right = observations[cursor + 1]
        start_frame = int(left["frame_number"])
        end_frame = int(right["frame_number"])
        if frame_number < start_frame or frame_number > end_frame:
            continue
        gap = end_frame - start_frame
        if max_gap_frames is not None and gap > max_gap_frames:
            # Do not invent a long trajectory across an extended disappearance.
            if frame_number not in (start_frame, end_frame):
                continue
            endpoint = left if frame_number == start_frame else right
            item = dict(endpoint)
            item["tracking_id"] = track_id
            visible.append(item)
            continue

        ratio = (frame_number - start_frame) / max(1, gap)
        item = {
            "tracking_id": track_id,
            "class_tracking_id": int(left.get("class_tracking_id", track_id)),
            "class_name": left["class_name"],
            "confidence": (
                float(left["confidence"])
                + (float(right["confidence"]) - float(left["confidence"])) * ratio
            ),
            "predicted": bool(left.get("predicted") or right.get("predicted")),
        }
        for field in BOX_FIELDS:
            item[field] = (
                float(left[field]) + (float(right[field]) - float(left[field])) * ratio
            )
        visible.append(item)

    return visible


def _draw_track(frame, item: dict) -> None:
    height, width = frame.shape[:2]
    x1 = max(0, min(width - 1, int(round(item["x1"]))))
    y1 = max(0, min(height - 1, int(round(item["y1"]))))
    x2 = max(0, min(width - 1, int(round(item["x2"]))))
    y2 = max(0, min(height - 1, int(round(item["y2"]))))
    if x2 <= x1 or y2 <= y1:
        return

    color = _TRACK_COLORS[(int(item["tracking_id"]) - 1) % len(_TRACK_COLORS)]
    thickness = max(2, round(min(width, height) / 500))
    font_scale = max(0.48, min(0.68, width / 900))
    font_thickness = max(1, thickness)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    display_id = int(item.get("class_tracking_id", item["tracking_id"]))
    label = f'{item["class_name"].upper()} #{display_id} {float(item["confidence"]):.0%}'
    (text_width, text_height), baseline = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
    )
    label_x = min(max(0, x1), max(0, width - text_width - 10))
    label_top = y1 - text_height - baseline - 8
    if label_top < 0:
        label_top = min(height - text_height - baseline - 4, y2 + 3)
    label_bottom = min(height - 1, label_top + text_height + baseline + 8)
    cv2.rectangle(
        frame,
        (label_x, max(0, label_top)),
        (min(width - 1, label_x + text_width + 10), label_bottom),
        (12, 18, 31),
        -1,
    )
    cv2.putText(
        frame,
        label,
        (label_x + 5, min(height - 2, label_top + text_height + 2)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        font_thickness,
        cv2.LINE_AA,
    )


def render_annotated_video(
    source_path: Path,
    output_path: Path,
    track_history: dict[int, list[dict]],
    progress_callback: Callable[[int, int], None] | None = None,
    confidence_threshold: float = ANNOTATION_CONFIDENCE_THRESHOLD,
    minimum_observations: int = MIN_TRACK_OBSERVATIONS,
    max_interpolation_gap_seconds: float = MAX_INTERPOLATION_GAP_SECONDS,
) -> tuple[Path, int, str | None]:
    """Render confirmed interpolated tracks at source FPS and mux original audio."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is not installed; cannot encode a browser-compatible annotated MP4.")

    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError("The source video could not be reopened for annotated-video rendering.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    silent_path = output_path.with_name("annotated_silent.mp4")
    encoded_path = output_path.with_name("annotated_encoded.tmp.mp4")
    writer = None
    rendered_frames = 0

    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if not fps or fps <= 0:
            fps = 25.0
        total_frames = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        ok, first_frame = capture.read()
        if not ok or first_frame is None:
            raise RuntimeError("No readable frames were available for annotated-video rendering.")

        render_tracks = filter_renderable_tracks(
            track_history,
            confidence_threshold=confidence_threshold,
            minimum_observations=minimum_observations,
        )
        max_gap_frames = max(1, int(round(fps * max(0.25, max_interpolation_gap_seconds))))

        height, width = first_frame.shape[:2]
        output_width = width + (width % 2)
        output_height = height + (height % 2)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(silent_path), fourcc, fps, (output_width, output_height))
        if not writer.isOpened():
            raise RuntimeError("OpenCV could not initialize the annotated-video encoder.")

        cursors: dict[int, int] = {}
        frame_number = 0
        frame = first_frame
        callback_interval = max(1, total_frames // 10) if total_frames else 100

        while True:
            for item in interpolate_track_boxes(
                render_tracks,
                frame_number,
                cursors,
                max_gap_frames=max_gap_frames,
            ):
                _draw_track(frame, item)

            if output_width != width or output_height != height:
                frame = cv2.copyMakeBorder(
                    frame, 0, output_height - height, 0, output_width - width,
                    cv2.BORDER_CONSTANT, value=(0, 0, 0),
                )
            writer.write(frame)
            rendered_frames += 1

            if progress_callback and rendered_frames % callback_interval == 0:
                progress_callback(rendered_frames, total_frames)

            frame_number += 1
            ok, frame = capture.read()
            if not ok or frame is None:
                break

        if rendered_frames == 0:
            raise RuntimeError("The annotated video contained no renderable frames.")

        writer.release()
        writer = None
        capture.release()

        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-filter_threads", "1",
            "-i", str(silent_path), "-i", str(source_path),
            "-map", "0:v:0", "-map", "1:a?",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24",
            "-threads", "1", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "96k", "-threads", "1",
            "-max_muxing_queue_size", "1024",
            "-movflags", "+faststart", "-shortest", str(encoded_path),
        ]
        try:
            result = subprocess.run(
                command, check=False, capture_output=True, text=True, timeout=None
            )
        except OSError as error:
            raise RuntimeError(f"Could not start FFmpeg: {error}") from error

        def describe_failure(process_result: subprocess.CompletedProcess) -> str:
            detail = (process_result.stderr or process_result.stdout or "").strip()
            if not detail:
                detail = f"exit code {process_result.returncode}; no diagnostic output"
            return detail[-1200:]

        video_note: str | None = None
        output_is_valid = (
            result.returncode == 0
            and encoded_path.is_file()
            and encoded_path.stat().st_size > 0
        )
        if not output_is_valid:
            mux_failure = describe_failure(result)
            logger.warning(
                "FFmpeg audio-mux encode failed for %s (%s); retrying video-only: %s",
                source_path.name,
                result.returncode,
                mux_failure,
            )
            encoded_path.unlink(missing_ok=True)
            fallback_command = [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-filter_threads", "1",
                "-i", str(silent_path),
                "-map", "0:v:0", "-an",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "25",
                "-threads", "1", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(encoded_path),
            ]
            fallback_result = subprocess.run(
                fallback_command, check=False, capture_output=True, text=True, timeout=None
            )
            fallback_is_valid = (
                fallback_result.returncode == 0
                and encoded_path.is_file()
                and encoded_path.stat().st_size > 0
            )
            if not fallback_is_valid:
                fallback_failure = describe_failure(fallback_result)
                raise RuntimeError(
                    "FFmpeg could not encode the annotated MP4. "
                    f"Audio-mux attempt: {mux_failure}. "
                    f"Video-only retry: {fallback_failure}."
                )
            video_note = (
                "The annotated MP4 is ready, but the original audio could not be retained. "
                "The video was successfully generated without audio."
            )
            logger.warning("Generated video-only annotated MP4 for %s", source_path.name)

        encoded_path.replace(output_path)
        return output_path, rendered_frames, video_note
    finally:
        if writer is not None:
            writer.release()
        capture.release()
        silent_path.unlink(missing_ok=True)
        encoded_path.unlink(missing_ok=True)
