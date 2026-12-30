"""Render a complete annotated MP4 from confirmed tracked observations.

Detection and association run only on sampled frames. Low-confidence boxes remain
available to ByteTrack internally, but exported overlays use a stricter display
policy and interpolate only across short observation gaps.
"""
from __future__ import annotations

import logging
import math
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


def match_clip_frame_range(
    best_frame_number: int,
    fps: float,
    total_frames: int,
    clip_duration_seconds: float = 8.0,
) -> tuple[int, int]:
    """Choose a short clip centred on the strongest target appearance."""
    safe_fps = float(fps) if math.isfinite(float(fps)) and float(fps) > 0 else 25.0
    clip_frames = max(1, int(round(max(1.0, float(clip_duration_seconds)) * safe_fps)))
    centre = max(0, int(best_frame_number))
    start_frame = max(0, centre - clip_frames // 2)
    end_frame = start_frame + clip_frames
    if total_frames > 0 and end_frame > total_frames:
        end_frame = total_frames
        start_frame = max(0, end_frame - clip_frames)
    return start_frame, max(start_frame + 1, end_frame)


def render_annotated_video(
    source_path: Path,
    output_path: Path,
    track_history: dict[int, list[dict]],
    progress_callback: Callable[[int, int], None] | None = None,
    confidence_threshold: float = ANNOTATION_CONFIDENCE_THRESHOLD,
    minimum_observations: int = MIN_TRACK_OBSERVATIONS,
    max_interpolation_gap_seconds: float = MAX_INTERPOLATION_GAP_SECONDS,
    start_frame: int = 0,
    end_frame: int | None = None,
    overlay_label: str | None = None,
    preserve_class_tracking_ids: bool = False,
) -> tuple[Path, int, str | None]:
    """Stream an annotated full video or a bounded match clip directly to FFmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is not installed; cannot encode a browser-compatible annotated MP4.")

    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError("The source video could not be reopened for annotated-video rendering.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Temporary encodes must be unique: Appwrite-backed match clips from
    # concurrent analysis jobs share the system temp directory.
    encoded_path = output_path.with_name(f"{output_path.stem}.encoded.tmp.mp4")
    process = None
    rendered_frames = 0
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if not fps or not math.isfinite(fps):
            fps = 25.0
        total_frames = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        clip_start_frame = max(0, int(start_frame))
        clip_end_frame = max(clip_start_frame + 1, int(end_frame)) if end_frame is not None else total_frames or None
        if total_frames > 0 and clip_end_frame is not None:
            clip_end_frame = min(total_frames, clip_end_frame)
        if clip_end_frame is not None and clip_end_frame <= clip_start_frame:
            raise RuntimeError("The requested annotated clip has no frames.")
        capture.set(cv2.CAP_PROP_POS_FRAMES, clip_start_frame)
        ok, first_frame = capture.read()
        if not ok or first_frame is None:
            raise RuntimeError("No readable frames were available for annotated-video rendering.")

        source_class_tracking_ids = {
            int(track_id): next(
                (
                    int(item["class_tracking_id"])
                    for item in observations
                    if item.get("class_tracking_id") is not None
                ),
                int(track_id),
            )
            for track_id, observations in track_history.items()
        }
        render_tracks = filter_renderable_tracks(
            track_history,
            confidence_threshold=confidence_threshold,
            minimum_observations=minimum_observations,
        )
        if preserve_class_tracking_ids:
            for track_id, observations in render_tracks.items():
                original_id = source_class_tracking_ids.get(int(track_id), int(track_id))
                for item in observations:
                    item["class_tracking_id"] = original_id
        max_gap_frames = max(1, int(round(fps * max(0.25, max_interpolation_gap_seconds))))
        height, width = first_frame.shape[:2]
        output_width, output_height = width + (width % 2), height + (height % 2)
        audio_input_options = ["-ss", f"{clip_start_frame / fps:.6f}"]
        if clip_end_frame is not None:
            audio_input_options.extend(["-t", f"{(clip_end_frame - clip_start_frame) / fps:.6f}"])
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-filter_threads", "1",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-video_size", f"{output_width}x{output_height}",
            "-framerate", f"{fps:.6f}", "-i", "pipe:0",
            *audio_input_options, "-i", str(source_path),
            "-map", "0:v:0", "-map", "1:a?",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "27",
            "-threads", "1", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "96k", "-threads", "1",
            "-max_muxing_queue_size", "1024",
            "-movflags", "+faststart", "-shortest", str(encoded_path),
        ]
        try:
            process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
            )
        except OSError as error:
            raise RuntimeError(f"Could not start FFmpeg: {error}") from error

        cursors: dict[int, int] = {}
        frame_number = clip_start_frame
        frame = first_frame
        clip_frame_count = max(0, clip_end_frame - clip_start_frame) if clip_end_frame is not None else total_frames
        callback_interval = max(1, clip_frame_count // 10) if clip_frame_count else 100
        while True:
            if clip_end_frame is not None and frame_number >= clip_end_frame:
                break
            for item in interpolate_track_boxes(
                render_tracks, frame_number, cursors, max_gap_frames=max_gap_frames
            ):
                _draw_track(frame, item)
            if overlay_label:
                overlay_text = overlay_label[:100]
                (overlay_width, overlay_height), _ = cv2.getTextSize(
                    overlay_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
                )
                panel_right = min(width - 1, overlay_width + 28)
                panel_bottom = min(height - 1, overlay_height + 22)
                cv2.rectangle(frame, (8, 8), (panel_right, panel_bottom), (12, 18, 31), -1)
                cv2.putText(
                    frame, overlay_text, (16, min(height - 2, overlay_height + 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA,
                )
            if output_width != width or output_height != height:
                frame = cv2.copyMakeBorder(
                    frame, 0, output_height - height, 0, output_width - width,
                    cv2.BORDER_CONSTANT, value=(0, 0, 0),
                )
            try:
                process.stdin.write(frame.tobytes())
            except (BrokenPipeError, OSError) as error:
                raise RuntimeError("FFmpeg stopped accepting annotated frames.") from error
            rendered_frames += 1
            if progress_callback and rendered_frames % callback_interval == 0:
                progress_callback(rendered_frames, clip_frame_count or total_frames or rendered_frames)
            frame_number += 1
            ok, frame = capture.read()
            if not ok or frame is None:
                break

        if rendered_frames == 0:
            raise RuntimeError("The annotated video contained no renderable frames.")
        process.stdin.close()
        stderr = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
        return_code = process.wait()
        if return_code != 0 or not encoded_path.is_file() or encoded_path.stat().st_size <= 0:
            raise RuntimeError(
                "FFmpeg could not encode the annotated MP4: "
                + (stderr.strip()[-1200:] or f"exit code {return_code}")
            )
        encoded_path.replace(output_path)
        return output_path, rendered_frames, None
    finally:
        if process is not None and process.poll() is None:
            try:
                if process.stdin and not process.stdin.closed:
                    process.stdin.close()
            except OSError:
                pass
            process.wait()
        capture.release()
        encoded_path.unlink(missing_ok=True)
