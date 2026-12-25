"""Background video sampling and object-detection job processing."""
from __future__ import annotations

import json
import logging
import math
import os
import threading
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import cv2

from app.services.database import DATA_DIR, get_connection
from app.services.object_detection import detect_objects

logger = logging.getLogger(__name__)
_JOB_LOCK = threading.Lock()

FRAME_INTERVAL_SECONDS = max(0.25, float(os.getenv("VISION_FRAME_INTERVAL_SECONDS", "1.0")))
MAX_ANALYSIS_FRAMES = max(1, int(os.getenv("VISION_MAX_ANALYSIS_FRAMES", "120")))
MAX_DETECTIONS_PER_FRAME = max(1, int(os.getenv("VISION_MAX_DETECTIONS_PER_FRAME", "50")))


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _set_job(job_id: str, **values: object) -> None:
    assignments = ", ".join(f"{column} = ?" for column in values)
    if not assignments:
        return
    with get_connection() as connection:
        connection.execute(
            f"UPDATE analysis_jobs SET {assignments} WHERE id = ?",
            (*values.values(), job_id),
        )


def _draw_preview(frame, detections: list[dict], destination: Path) -> None:
    preview = frame.copy()
    for item in detections:
        x1, y1 = int(item["x1"]), int(item["y1"])
        x2, y2 = int(item["x2"]), int(item["y2"])
        label = f'{item["class_name"]} {item["confidence"]:.0%}'
        cv2.rectangle(preview, (x1, y1), (x2, y2), (117, 211, 173), 2)
        text_y = max(22, y1 - 8)
        cv2.putText(
            preview,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (117, 211, 173),
            2,
            cv2.LINE_AA,
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), preview):
        raise RuntimeError("Could not save the annotated detection preview.")


def _run_job(job_id: str) -> None:
    with get_connection() as connection:
        job = connection.execute(
            "SELECT id, video_id FROM analysis_jobs WHERE id = ?", (job_id,)
        ).fetchone()
        if job is None:
            logger.warning("Analysis job %s no longer exists", job_id)
            return
        video = connection.execute(
            "SELECT storage_path FROM videos WHERE id = ?", (job["video_id"],)
        ).fetchone()

    if video is None:
        raise FileNotFoundError("The source video record no longer exists.")
    video_path = Path(video["storage_path"])
    if not video_path.is_file():
        raise FileNotFoundError("The uploaded video file is missing from persistent storage.")

    _set_job(
        job_id,
        status="processing",
        progress=0.0,
        message="Loading the object detection model...",
        started_at=_now(),
        error=None,
    )

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError("The uploaded video could not be decoded. Try an MP4 encoded with H.264.")

    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        duration_seconds = frame_count / fps if frame_count > 0 else None
        frame_stride = max(1, int(round(fps * FRAME_INTERVAL_SECONDS)))

        if frame_count > 0:
            sampling_stride = max(frame_stride, int(math.ceil(frame_count / MAX_ANALYSIS_FRAMES)))
            frame_positions = list(range(0, frame_count, sampling_stride))[:MAX_ANALYSIS_FRAMES]
        else:
            frame_positions = []
        planned_frames = len(frame_positions) if frame_positions else MAX_ANALYSIS_FRAMES

        _set_job(
            job_id,
            total_frames=planned_frames,
            duration_seconds=round(duration_seconds, 2) if duration_seconds is not None else None,
            message="Sampling video frames for object detection...",
        )

        summary_counts: Counter[str] = Counter()
        total_detections = 0
        processed_frames = 0
        preview_path: Path | None = None
        model_name = "YOLO26n (COCO)"

        if frame_positions:
            frames_to_process = ((position, None) for position in frame_positions)
        else:
            def sequential_frames():
                current = 0
                yielded = 0
                while yielded < MAX_ANALYSIS_FRAMES:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    if current % frame_stride == 0:
                        yield current, frame
                        yielded += 1
                    current += 1
            frames_to_process = sequential_frames()

        for frame_number, prefetched_frame in frames_to_process:
            if prefetched_frame is None:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
                ok, frame = capture.read()
            else:
                ok, frame = True, prefetched_frame
            if not ok or frame is None:
                continue

            detections, model_name = detect_objects(frame)
            detections = detections[:MAX_DETECTIONS_PER_FRAME]
            frame_height, frame_width = frame.shape[:2]
            timestamp_seconds = frame_number / fps
            rows = []
            for item in detections:
                summary_counts[item["class_name"]] += 1
                rows.append(
                    (
                        str(uuid4()),
                        job_id,
                        frame_number,
                        round(timestamp_seconds, 3),
                        item["class_id"],
                        item["class_name"],
                        item["confidence"],
                        item["x1"] / frame_width,
                        item["y1"] / frame_height,
                        item["x2"] / frame_width,
                        item["y2"] / frame_height,
                        frame_width,
                        frame_height,
                    )
                )

            with get_connection() as connection:
                if rows:
                    connection.executemany(
                        """INSERT INTO object_detections
                           (id, job_id, frame_number, timestamp_seconds, class_id, class_name,
                            confidence, x1, y1, x2, y2, frame_width, frame_height)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        rows,
                    )
                if detections and preview_path is None:
                    preview_path = DATA_DIR / "analysis" / job_id / "preview.jpg"
                    _draw_preview(frame, detections, preview_path)

                processed_frames += 1
                total_detections += len(detections)
                progress = min(99.0, processed_frames / max(planned_frames, 1) * 100.0)
                connection.execute(
                    """UPDATE analysis_jobs
                       SET processed_frames = ?, progress = ?, detection_count = ?,
                           preview_path = ?, model_name = ?, message = ?
                       WHERE id = ?""",
                    (
                        processed_frames,
                        progress,
                        total_detections,
                        str(preview_path) if preview_path else None,
                        model_name,
                        f"Detecting objects in sampled frames ({processed_frames}/{planned_frames})...",
                        job_id,
                    ),
                )

        if processed_frames == 0:
            raise ValueError("No readable frames were found in the uploaded video.")

        summary = {
            "frames_analyzed": processed_frames,
            "total_detections": total_detections,
            "duration_seconds": round(duration_seconds, 2) if duration_seconds is not None else 0.0,
            "objects_by_class": dict(summary_counts.most_common()),
            "model": model_name,
            "sampling_interval_seconds": FRAME_INTERVAL_SECONDS,
        }
        final_message = (
            f"Object detection finished: {total_detections} object observations "
            f"across {processed_frames} sampled frames."
        )
        _set_job(
            job_id,
            status="completed",
            progress=100.0,
            processed_frames=processed_frames,
            total_frames=planned_frames,
            detection_count=total_detections,
            summary_json=json.dumps(summary),
            model_name=model_name,
            message=final_message,
            error=None,
            completed_at=_now(),
        )
        logger.info("Analysis job %s completed: %s", job_id, final_message)
    finally:
        capture.release()


def process_analysis_job(job_id: str) -> None:
    """Run a queued analysis job; failures are persisted for the polling API."""
    with _JOB_LOCK:
        try:
            _run_job(job_id)
        except Exception as error:
            logger.exception("Object detection failed for analysis job %s", job_id)
            _set_job(
                job_id,
                status="failed",
                message="Object detection failed.",
                error=str(error)[:1000],
                completed_at=_now(),
            )
