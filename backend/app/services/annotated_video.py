"""Render a complete annotated MP4 from tracked sample-frame observations.

Object detection runs on sampled frames to keep CPU usage bounded. Bounding
boxes are linearly interpolated between observations of the same track and
drawn on every original video frame. This creates smooth playback without
claiming that the detector ran on every source frame.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Callable

import cv2


BOX_FIELDS = ("x1", "y1", "x2", "y2")


def interpolate_track_boxes(
    track_history: dict[int, list[dict]],
    frame_number: int,
    cursors: dict[int, int] | None = None,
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
            if frame_number != int(left["frame_number"]):
                continue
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

        span = max(1, end_frame - start_frame)
        ratio = (frame_number - start_frame) / span
        item = {
            "tracking_id": track_id,
            "class_name": left["class_name"],
            "confidence": (
                float(left["confidence"])
                + (float(right["confidence"]) - float(left["confidence"])) * ratio
            ),
        }
        for field in BOX_FIELDS:
            item[field] = (
                float(left[field]) + (float(right[field]) - float(left[field])) * ratio
            )
        visible.append(item)

    return visible


def _draw_track(frame, item: dict) -> None:
    x1, y1 = int(round(item["x1"])), int(round(item["y1"]))
    x2, y2 = int(round(item["x2"])), int(round(item["y2"]))
    color = (117, 211, 173)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label = f'{item["class_name"].upper()} #{item["tracking_id"]} {float(item["confidence"]):.0%}'
    text_y = max(20, y1 - 7)
    (text_width, text_height), baseline = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2
    )
    cv2.rectangle(
        frame,
        (x1, max(0, text_y - text_height - baseline - 5)),
        (x1 + text_width + 8, text_y + 2),
        (12, 18, 31),
        -1,
    )
    cv2.putText(
        frame,
        label,
        (x1 + 4, text_y - 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        color,
        2,
        cv2.LINE_AA,
    )


def render_annotated_video(
    source_path: Path,
    output_path: Path,
    track_history: dict[int, list[dict]],
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[Path, int]:
    """Render interpolated track overlays at the source FPS and mux original audio."""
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

        height, width = first_frame.shape[:2]
        output_width = width + (width % 2)
        output_height = height + (height % 2)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(silent_path), fourcc, fps, (output_width, output_height)
        )
        if not writer.isOpened():
            raise RuntimeError("OpenCV could not initialize the annotated-video encoder.")

        cursors: dict[int, int] = {}
        frame_number = 0
        frame = first_frame
        callback_interval = max(1, total_frames // 10) if total_frames else 100

        while True:
            for item in interpolate_track_boxes(track_history, frame_number, cursors):
                _draw_track(frame, item)

            if output_width != width or output_height != height:
                frame = cv2.copyMakeBorder(
                    frame,
                    0,
                    output_height - height,
                    0,
                    output_width - width,
                    cv2.BORDER_CONSTANT,
                    value=(0, 0, 0),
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
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(silent_path),
            "-i",
            str(source_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            "-shortest",
            str(encoded_path),
        ]
        try:
            result = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=None,
            )
        except OSError as error:
            raise RuntimeError(f"Could not start FFmpeg: {error}") from error

        if result.returncode != 0 or not encoded_path.is_file() or encoded_path.stat().st_size == 0:
            detail = (result.stderr or result.stdout or "unknown FFmpeg error").strip()
            raise RuntimeError(f"FFmpeg could not encode the annotated MP4: {detail[-1200:]}")

        encoded_path.replace(output_path)
        return output_path, rendered_frames
    finally:
        if writer is not None:
            writer.release()
        capture.release()
        silent_path.unlink(missing_ok=True)
        encoded_path.unlink(missing_ok=True)
