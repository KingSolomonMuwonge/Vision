"""Background video sampling and object-detection job processing."""
from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import shutil
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import cv2

from app.services.annotated_video import (
    ANNOTATION_CONFIDENCE_THRESHOLD,
    TRACK_VISIBLE_CONFIDENCE_THRESHOLD,
    MAX_INTERPOLATION_GAP_SECONDS,
    MIN_TRACK_OBSERVATIONS,
    filter_renderable_tracks,
    interpolate_track_boxes,
    render_annotated_video,
)
from app.services.database import DATA_DIR, get_connection
from app.services.object_detection import detect_objects
from app.services.object_tracking import ByteTrack, LOW_SCORE_THRESHOLD
from app.services.object_identity import (
    build_object_identity_profiles,
    extract_visual_attributes,
    save_track_thumbnail,
)
from app.services.track_reconciliation import reconcile_track_fragments

logger = logging.getLogger(__name__)

FRAME_INTERVAL_SECONDS = max(0.25, float(os.getenv("VISION_FRAME_INTERVAL_SECONDS", "0.25")))
MAX_ANALYSIS_FRAMES = max(1, int(os.getenv("VISION_MAX_ANALYSIS_FRAMES", "360")))
MAX_DETECTIONS_PER_FRAME = max(1, int(os.getenv("VISION_MAX_DETECTIONS_PER_FRAME", "50")))


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _set_job(job_id: str, **values: object) -> None:
    assignments = ", ".join(f"{column} = ?" for column in values)
    if not assignments:
        return

    query = f"UPDATE analysis_jobs SET {assignments} WHERE id = ?"
    parameters = (*values.values(), job_id)

    for attempt in range(5):
        try:
            with get_connection() as connection:
                connection.execute(query, parameters)
            return
        except sqlite3.OperationalError as error:
            message = str(error).lower()
            if attempt == 4 or ("locked" not in message and "busy" not in message):
                raise
            time.sleep(0.2 * (attempt + 1))


def _draw_preview(frame, detections: list[dict], destination: Path) -> None:
    preview = frame.copy()
    for item in detections:
        x1, y1 = int(item["x1"]), int(item["y1"])
        x2, y2 = int(item["x2"]), int(item["y2"])
        display_id = item.get("class_tracking_id", item.get("tracking_id", "—"))
        label = f'{item["class_name"].upper()} #{display_id} {item["confidence"]:.0%}'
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
        message="Loading the YOLOX-Nano object detector...",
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
            sampling_stride = max(
                frame_stride,
                int(math.ceil(frame_count / MAX_ANALYSIS_FRAMES)),
            )
            frame_positions = list(range(0, frame_count, sampling_stride))[:MAX_ANALYSIS_FRAMES]
            planned_frames = len(frame_positions)
            actual_sampling_interval = sampling_stride / fps
        else:
            frame_positions = []
            planned_frames = MAX_ANALYSIS_FRAMES
            actual_sampling_interval = frame_stride / fps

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
        model_name = "YOLOX-Nano (COCO)"
        tracker = ByteTrack()
        track_history: dict[int, list[dict]] = {}

        if frame_positions:
            frames_to_process = ((position, None) for position in frame_positions)
        else:
            def sequential_frames():
                current_frame = 0
                yielded_frames = 0
                while yielded_frames < MAX_ANALYSIS_FRAMES:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    if current_frame % frame_stride == 0:
                        yield current_frame, frame
                        yielded_frames += 1
                    current_frame += 1

            frames_to_process = sequential_frames()

        for frame_number, prefetched_frame in frames_to_process:
            if prefetched_frame is None:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
                ok, frame = capture.read()
            else:
                ok, frame = True, prefetched_frame
            if not ok or frame is None:
                continue

            detections, model_name = detect_objects(frame, confidence_threshold=LOW_SCORE_THRESHOLD)
            detections = detections[:MAX_DETECTIONS_PER_FRAME]
            detections = tracker.update(detections, delta_seconds=actual_sampling_interval)
            frame_height, frame_width = frame.shape[:2]
            for item in detections:
                tracking_id = int(item["tracking_id"])
                appearance = extract_visual_attributes(
                    frame,
                    (item["x1"], item["y1"], item["x2"], item["y2"]),
                    str(item["class_name"]),
                    float(item["confidence"]),
                )
                track_history.setdefault(tracking_id, []).append({
                    "frame_number": frame_number,
                    "class_name": item["class_name"],
                    "class_id": int(item["class_id"]),
                    "confidence": float(item["confidence"]),
                    "x1": float(item["x1"]),
                    "y1": float(item["y1"]),
                    "x2": float(item["x2"]),
                    "y2": float(item["y2"]),
                    "appearance": appearance,
                })

            # Kalman prediction overlays are intentionally disabled for this build.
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
                        item["tracking_id"],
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
                           (id, job_id, frame_number, timestamp_seconds, tracking_id, class_id, class_name,
                            confidence, x1, y1, x2, y2, frame_width, frame_height)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        rows,
                    )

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

        partial = frame_count > 0 and processed_frames < planned_frames
        if frame_count <= 0:
            planned_frames = processed_frames

        annotated_video_path: Path | None = None
        annotated_video_warning: str | None = None
        annotated_video_note: str | None = None

        # Consolidate only strongly supported tracker fragments before profiles,
        # API timelines and annotated-video labels are generated. ByteTrack's
        # matching policy and detector thresholds remain unchanged.
        track_history, track_id_map, merged_track_fragments = reconcile_track_fragments(
            track_history,
            fps=fps,
        )
        remapped_track_rows = [
            (canonical_id, job_id, original_id)
            for original_id, canonical_id in track_id_map.items()
            if original_id != canonical_id
        ]
        if remapped_track_rows:
            with get_connection() as connection:
                connection.executemany(
                    "UPDATE object_detections SET tracking_id = ? WHERE job_id = ? AND tracking_id = ?",
                    remapped_track_rows,
                )

        renderable_tracks = filter_renderable_tracks(
            track_history,
            confidence_threshold=ANNOTATION_CONFIDENCE_THRESHOLD,
            minimum_observations=MIN_TRACK_OBSERVATIONS,
        )
        annotated_tracks = len(renderable_tracks)

        # Profile confirmed tracks only; detection and tracking policy is unchanged.
        identity_profiles = build_object_identity_profiles(
            renderable_tracks,
            fps=fps,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        identity_thumbnail_dir = DATA_DIR / "analysis" / job_id / "objects"
        for profile in identity_profiles:
            tracking_id = int(profile["tracking_id"])
            thumbnail_path = identity_thumbnail_dir / f"{tracking_id}.jpg"
            if save_track_thumbnail(capture, renderable_tracks[tracking_id], thumbnail_path):
                profile["thumbnail_url"] = f"/api/v1/videos/jobs/{job_id}/objects/{tracking_id}/thumbnail"
            else:
                profile["thumbnail_url"] = None

        summary_counts = Counter(
            item["class_name"]
            for observations in renderable_tracks.values()
            for item in observations
            if not bool(item.get("predicted"))
        )

        # Build the single-frame preview from the same confirmed-track policy
        # as the full MP4, rather than exposing a one-off or weak detection.
        if renderable_tracks:
            preview_frame_number = min(
                int(observations[0]["frame_number"])
                for observations in renderable_tracks.values()
            )
            capture.set(cv2.CAP_PROP_POS_FRAMES, preview_frame_number)
            preview_ok, preview_frame = capture.read()
            if preview_ok and preview_frame is not None:
                preview_boxes = interpolate_track_boxes(
                    renderable_tracks,
                    preview_frame_number,
                )
                if preview_boxes:
                    preview_path = DATA_DIR / "analysis" / job_id / "preview.jpg"
                    _draw_preview(preview_frame, preview_boxes, preview_path)

        source_size_bytes = video_path.stat().st_size
        minimum_free_bytes = int(source_size_bytes * 2.0) + 32 * 1024 * 1024
        free_bytes = shutil.disk_usage(DATA_DIR).free

        if free_bytes < minimum_free_bytes:
            annotated_video_warning = (
                "There is not enough free space on the Railway volume to render a second video copy. "
                f"Available: {free_bytes // (1024 * 1024)} MB; "
                f"estimated required: {minimum_free_bytes // (1024 * 1024)} MB."
            )
            logger.warning("Skipping annotated video for job %s: %s", job_id, annotated_video_warning)
        else:
            _set_job(
                job_id,
                progress=max(90.0, min(98.0, float(processed_frames) / max(planned_frames, 1) * 90.0)),
                message="Rendering the complete annotated video with interpolated tracking boxes...",
            )
            try:
                output_path = DATA_DIR / "analysis" / job_id / "annotated.mp4"

                def report_render_progress(rendered: int, total: int) -> None:
                    if total > 0:
                        render_progress = 90.0 + min(8.0, rendered / total * 8.0)
                        _set_job(
                            job_id,
                            progress=render_progress,
                            message=f"Rendering annotated video ({rendered}/{total} original frames)...",
                        )

                annotated_video_path, rendered_frame_count, annotated_video_note = render_annotated_video(
                    video_path,
                    output_path,
                    track_history,
                    progress_callback=report_render_progress,
                    confidence_threshold=ANNOTATION_CONFIDENCE_THRESHOLD,
                    minimum_observations=MIN_TRACK_OBSERVATIONS,
                    max_interpolation_gap_seconds=MAX_INTERPOLATION_GAP_SECONDS,
                )
                logger.info(
                    "Rendered annotated video for job %s: %s frames, %s tracked IDs",
                    job_id,
                    rendered_frame_count,
                    tracker.tracked_entity_count,
                )
            except Exception as error:
                logger.exception("Could not render annotated video for job %s", job_id)
                annotated_video_warning = str(error)[:1000]
                annotated_video_path = None

        summary = {
            "object_profiles": identity_profiles,
            "frames_analyzed": processed_frames,
            "total_detections": total_detections,
            "tracked_entities": annotated_tracks,
            "raw_tracker_ids": tracker.tracked_entity_count,
            "merged_track_fragments": merged_track_fragments,
            "tracking_model": "ByteTrack-style Kalman + two-stage association with conservative fragment reconciliation",
            "annotated_video_frames": rendered_frame_count if annotated_video_path else 0,
            "annotated_tracks": annotated_tracks if annotated_video_path else 0,
            "annotation_confidence_threshold": ANNOTATION_CONFIDENCE_THRESHOLD,
            "annotation_visible_confidence_threshold": TRACK_VISIBLE_CONFIDENCE_THRESHOLD,
            "annotation_min_observations": MIN_TRACK_OBSERVATIONS,
            "annotated_video_warning": annotated_video_warning,
            "annotated_video_note": annotated_video_note,
            "duration_seconds": round(duration_seconds, 2) if duration_seconds is not None else 0.0,
            "objects_by_class": dict(summary_counts.most_common()),
            "model": model_name,
            "sampling_interval_seconds": round(actual_sampling_interval, 3),
            "warning": (
                f"Only {processed_frames} of {planned_frames} planned frames could be decoded."
                if partial else None
            ),
        }

        if partial:
            final_status = "partial"
            final_message = (
                f"Partial detection: analysed {processed_frames} of {planned_frames} planned frames. "
                "Some frames could not be decoded."
            )
        else:
            final_status = "completed"
            final_message = (
                f"Object detection finished: {total_detections} object observations "
                f"across {processed_frames} sampled frames."
            )

        _set_job(
            job_id,
            status=final_status,
            progress=100.0,
            processed_frames=processed_frames,
            total_frames=planned_frames,
            detection_count=total_detections,
            summary_json=json.dumps(summary),
            model_name=model_name,
            message=(
                final_message + " The full annotated MP4 is ready for playback."
                if annotated_video_path else
                final_message + (
                    " Annotated video was not generated: " + annotated_video_warning
                    if annotated_video_warning else ""
                )
            ),
            annotated_video_path=str(annotated_video_path) if annotated_video_path else None,
            preview_path=str(preview_path) if preview_path else None,
            error=None,
            completed_at=_now(),
        )
        logger.info("Analysis job %s %s: %s", job_id, final_status, final_message)
    finally:
        capture.release()


def process_analysis_job(job_id: str) -> None:
    """Run a queued analysis job; failures are persisted with lock retries."""
    try:
        _run_job(job_id)
    except Exception as error:
        logger.exception("Object detection failed for analysis job %s", job_id)
        try:
            _set_job(
                job_id,
                status="failed",
                message="Object detection failed. Review the error and try again.",
                error=str(error)[:1000],
                completed_at=_now(),
            )
        except Exception:
            logger.critical(
                "Could not persist failed state for job %s after retrying the database write.",
                job_id,
                exc_info=True,
            )
