"""Background video sampling and object-detection job processing."""
from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import shutil
import tempfile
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
from app.services.appwrite_storage import is_configured as appwrite_storage_is_configured, materialize_video, upload_media_asset
from app.services.object_detection import detect_objects
from app.services.object_tracking import ByteTrack, LOW_SCORE_THRESHOLD
from app.services.object_identity import (
    build_object_identity_profiles,
    extract_visual_attributes,
    save_track_thumbnail,
)
from app.services.reid_features import (
    REID_MAX_SAMPLES_PER_TRACK,
    ReIdFeatureExtractor,
    reid_sample_interval_seconds,
)
from app.services.vehicle_recognition import VehicleDINORecognizer
from app.services.camera_motion import CameraMotionCompensator, estimate_camera_motion
from app.services.object_reidentification import verify_tracklets_against_profile_registry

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
            "SELECT id, video_id, summary_json FROM analysis_jobs WHERE id = ?", (job_id,)
        ).fetchone()
        if job is None:
            logger.warning("Analysis job %s no longer exists", job_id)
            return
        video = connection.execute(
            "SELECT storage_path FROM videos WHERE id = ?", (job["video_id"],)
        ).fetchone()

    if video is None:
        raise FileNotFoundError("The source video record no longer exists.")
    job_options = json.loads(job["summary_json"]) if job["summary_json"] else {}
    target_config = job_options.get("target_search") if isinstance(job_options, dict) else None
    target_image_path = Path(target_config["reference_path"]) if isinstance(target_config, dict) and target_config.get("reference_path") else None
    target_type = str(target_config.get("object_type", "")) if isinstance(target_config, dict) else None
    try:
        with materialize_video(str(video["storage_path"])) as video_path:
            _run_job_with_video(
                job_id,
                video_path,
                video_id=str(job["video_id"]),
                target_image_path=target_image_path,
                target_type=target_type,
            )
    finally:
        if target_image_path is not None:
            reference_root = (DATA_DIR / "analysis" / "target-references").resolve()
            resolved_reference = target_image_path.resolve()
            if reference_root in resolved_reference.parents:
                resolved_reference.unlink(missing_ok=True)


def _run_job_with_video(
    job_id: str,
    video_path: Path,
    video_id: str | None = None,
    target_image_path: Path | None = None,
    target_type: str | None = None,
) -> None:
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
        camera_compensator = CameraMotionCompensator()
        previous_frame = None
        previous_detections: list[dict] = []
        reid_extractor = ReIdFeatureExtractor()
        target_reference_vector = None
        target_allowed_classes = {"person"} if target_type == "person" else {"car", "bus", "truck"} if target_type == "vehicle" else set()
        if target_image_path is not None and target_image_path.is_file() and target_allowed_classes:
            target_image = cv2.imread(str(target_image_path), cv2.IMREAD_COLOR)
            if target_image is None or target_image.size == 0:
                raise ValueError("The saved target reference image could not be decoded.")
            target_height, target_width = target_image.shape[:2]
            target_features = reid_extractor.extract(
                target_image, (0, 0, target_width, target_height),
                "person" if target_type == "person" else "car",
            )
            target_embedding = target_features.get("embedding")
            if not target_embedding:
                raise ValueError("Vision could not create an appearance embedding from the target reference image.")
            import numpy as np
            target_reference_vector = np.asarray(target_embedding, dtype=np.float32)
        target_candidate_scores: dict[int, dict] = {}
        vehicle_recognizer = VehicleDINORecognizer()
        vehicle_dino_samples: Counter[int] = Counter()
        vehicle_dino_total = 0
        max_vehicle_dino_samples_per_track = max(1, int(os.getenv('VISION_VEHICLE_DINO_MAX_SAMPLES_PER_TRACK', '3')))
        max_vehicle_dino_inferences = max(1, int(os.getenv('VISION_VEHICLE_DINO_MAX_INFERENCES', '120')))
        last_reid_frame: dict[int, int] = {}
        reid_sample_count: Counter[int] = Counter()
        # Spread up to twenty-four appearance samples across the clip. The
        # shorter interval gives brief fragments multiple embeddings while
        # the per-track cap retains coverage across long clips.
        reid_sampling_interval_seconds = reid_sample_interval_seconds(duration_seconds)
        reid_sample_interval_frames = max(1, int(round(fps * reid_sampling_interval_seconds)))
        max_reid_samples_per_track = REID_MAX_SAMPLES_PER_TRACK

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
            camera_transform, camera_quality = estimate_camera_motion(
                previous_frame,
                frame,
                previous_detections,
                detections,
            )
            detections = tracker.update(
                detections,
                delta_seconds=actual_sampling_interval,
                camera_motion=camera_transform if camera_quality > 0.0 else None,
            )
            camera_compensator.update(camera_transform, camera_quality)
            frame_height, frame_width = frame.shape[:2]
            for item in detections:
                tracking_id = int(item["tracking_id"])
                box = (item["x1"], item["y1"], item["x2"], item["y2"])
                appearance = extract_visual_attributes(
                    frame,
                    box,
                    str(item["class_name"]),
                    float(item["confidence"]),
                )
                identity_features = {
                    "embedding": None,
                    "embedding_model": None,
                    "colour_histogram": [],
                }
                vehicle_features = None
                if (
                    vehicle_recognizer.enabled
                    and str(item["class_name"]).casefold() in {"car", "bus", "truck"}
                    and vehicle_dino_samples[tracking_id] < max_vehicle_dino_samples_per_track
                    and vehicle_dino_total < max_vehicle_dino_inferences
                    and float(item["confidence"]) >= max(0.25, LOW_SCORE_THRESHOLD + 0.12)
                ):
                    vehicle_features = vehicle_recognizer.extract(frame, box)
                    vehicle_dino_samples[tracking_id] += 1
                    vehicle_dino_total += 1
                last_feature_frame = last_reid_frame.get(tracking_id)
                should_extract_embedding = (
                    float(item["confidence"]) >= max(0.20, LOW_SCORE_THRESHOLD + 0.10)
                    and (
                        last_feature_frame is None
                        or frame_number - last_feature_frame >= reid_sample_interval_frames
                    )
                ) and reid_sample_count[tracking_id] < max_reid_samples_per_track
                if should_extract_embedding:
                    identity_features = reid_extractor.extract(
                        frame,
                        box,
                        str(item["class_name"]),
                    )
                    last_reid_frame[tracking_id] = frame_number
                    reid_sample_count[tracking_id] += 1
                    if (
                        target_reference_vector is not None
                        and str(item["class_name"]).casefold() in target_allowed_classes
                        and identity_features.get("embedding")
                    ):
                        candidate_vector = np.asarray(identity_features["embedding"], dtype=np.float32)
                        similarity = float(np.dot(target_reference_vector, candidate_vector))
                        if math.isfinite(similarity):
                            candidate = target_candidate_scores.setdefault(
                                tracking_id,
                                {
                                    "scores": [],
                                    "best_score": -1.0,
                                    "best_timestamp_seconds": 0.0,
                                    "best_frame_number": frame_number,
                                },
                            )
                            candidate["scores"].append(similarity)
                            if similarity > candidate["best_score"]:
                                candidate["best_score"] = similarity
                                candidate["best_timestamp_seconds"] = round(frame_number / fps, 3)
                                candidate["best_frame_number"] = frame_number

                center_x = (float(item["x1"]) + float(item["x2"])) / 2.0
                center_y = (float(item["y1"]) + float(item["y2"])) / 2.0
                stable_x, stable_y = camera_compensator.stabilise_point(center_x, center_y)
                track_history.setdefault(tracking_id, []).append({
                    "frame_number": frame_number,
                    "class_name": item["class_name"],
                    "class_id": int(item["class_id"]),
                    "confidence": float(item["confidence"]),
                    "x1": float(item["x1"]),
                    "y1": float(item["y1"]),
                    "x2": float(item["x2"]),
                    "y2": float(item["y2"]),
                    "camera_center_x": stable_x,
                    "camera_center_y": stable_y,
                    "appearance": appearance,
                    "reid_embedding": identity_features.get("embedding"),
                    "embedding_model": identity_features.get("embedding_model"),
                    "colour_histogram": identity_features.get("colour_histogram", []),
                    "vehicle_recognition": vehicle_features or {},
                    "vehicle_dino_embedding": (vehicle_features or {}).get("reid_embedding"),
                })

            previous_frame = frame.copy()
            previous_detections = [
                {key: float(item[key]) for key in ("x1", "y1", "x2", "y2")}
                for item in detections
            ]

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

        annotated_video_path: str | None = None
        annotated_video_warning: str | None = None
        rendered_frame_count = 0
        annotated_video_note: str | None = None

        # Only confirmed tracklets are eligible for cross-fragment identity
        # matching. Appearance embeddings, camera-stabilised movement, temporal
        # continuity and class-family consistency decide whether they share an
        # Object ID. The underlying detector remains unchanged.
        confirmed_tracklets = filter_renderable_tracks(
            track_history,
            confidence_threshold=ANNOTATION_CONFIDENCE_THRESHOLD,
            minimum_observations=MIN_TRACK_OBSERVATIONS,
        )
        (
            reconciled_tracks, track_id_map, identity_metadata,
            merged_track_fragments, identity_registry_diagnostics,
        ) = verify_tracklets_against_profile_registry(confirmed_tracklets, fps=fps)
        renderable_tracks = filter_renderable_tracks(
            reconciled_tracks,
            confidence_threshold=ANNOTATION_CONFIDENCE_THRESHOLD,
            minimum_observations=MIN_TRACK_OBSERVATIONS,
        )
        annotated_tracks = len(renderable_tracks)

        # Rewrite the persisted detection rows so the timeline, profiles and MP4
        # all refer to the same canonical object and refined temporal class.
        canonical_classes = {
            canonical_id: (
                int(observations[0].get("class_id", -1)),
                str(observations[0].get("class_name", "object")),
            )
            for canonical_id, observations in renderable_tracks.items()
        }
        remapped_rows = []
        for original_id, canonical_id in track_id_map.items():
            if canonical_id not in canonical_classes:
                continue
            class_id, class_name = canonical_classes[canonical_id]
            remapped_rows.append((canonical_id, class_id, class_name, job_id, original_id))
        if remapped_rows:
            with get_connection() as connection:
                connection.executemany(
                    """UPDATE object_detections
                       SET tracking_id = ?, class_id = ?, class_name = ?
                       WHERE job_id = ? AND tracking_id = ?""",
                    remapped_rows,
                )

        # Profiles are per physical object, not per temporary ByteTrack ID.
        identity_profiles = build_object_identity_profiles(
            renderable_tracks,
            fps=fps,
            frame_width=frame_width,
            frame_height=frame_height,
            object_metadata=identity_metadata,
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
        use_appwrite_storage = appwrite_storage_is_configured()
        if use_appwrite_storage:
            # Keep generated output in the container's temporary workspace.
            # The Railway data volume can be nearly full because source videos
            # and application state no longer belong there.
            render_root = Path(tempfile.gettempdir()) / "vision-annotated"
        else:
            render_root = DATA_DIR / "analysis" / job_id
        render_root.mkdir(parents=True, exist_ok=True)

        minimum_free_bytes = int(source_size_bytes * 1.25) + 8 * 1024 * 1024
        free_bytes = shutil.disk_usage(render_root).free

        if free_bytes < minimum_free_bytes:
            storage_location = "temporary processing workspace" if use_appwrite_storage else "Railway volume"
            annotated_video_warning = (
                f"There is not enough free space in the {storage_location} to render the annotated video. "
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
            output_path = render_root / f"vision-{job_id}-annotated.mp4"
            try:
                def report_render_progress(rendered: int, total: int) -> None:
                    if total > 0:
                        render_progress = 90.0 + min(8.0, rendered / total * 8.0)
                        _set_job(
                            job_id,
                            progress=render_progress,
                            message=f"Rendering annotated video ({rendered}/{total} original frames)...",
                        )

                rendered_path, rendered_frame_count, annotated_video_note = render_annotated_video(
                    video_path,
                    output_path,
                    renderable_tracks,
                    progress_callback=report_render_progress,
                    confidence_threshold=ANNOTATION_CONFIDENCE_THRESHOLD,
                    minimum_observations=MIN_TRACK_OBSERVATIONS,
                    max_interpolation_gap_seconds=MAX_INTERPOLATION_GAP_SECONDS,
                )

                if use_appwrite_storage:
                    file_id = upload_media_asset(
                        rendered_path,
                        video_id=video_id or job_id,
                        filename=f"vision-{job_id}-annotated.mp4",
                        content_type="video/mp4",
                        asset_type="annotated_video",
                        created_at=_now(),
                    )
                    annotated_video_path = f"appwrite://{file_id}"
                    rendered_path.unlink(missing_ok=True)
                else:
                    annotated_video_path = str(rendered_path)

                logger.info(
                    "Rendered annotated video for job %s: %s frames, %s tracked IDs; storage=%s",
                    job_id,
                    rendered_frame_count,
                    tracker.tracked_entity_count,
                    "Appwrite" if use_appwrite_storage else "Railway",
                )
            except Exception as error:
                logger.exception("Could not render or store annotated video for job %s", job_id)
                annotated_video_warning = str(error)[:1000]
                annotated_video_path = None
                if use_appwrite_storage:
                    output_path.unlink(missing_ok=True)
        target_search_summary = None
        if target_reference_vector is not None:
            profiles_by_tracking_id = {
                int(profile.get("tracking_id", -1)): profile
                for profile in identity_profiles
                if isinstance(profile, dict) and profile.get("tracking_id") is not None
            }
            ranked_target_matches = []
            for tracking_id, candidate in target_candidate_scores.items():
                profile = profiles_by_tracking_id.get(tracking_id)
                if profile is None or not candidate["scores"]:
                    continue
                strongest = sorted(candidate["scores"], reverse=True)[:3]
                ranked_target_matches.append({
                    "tracking_id": tracking_id,
                    "object_id": profile.get("object_id") or f"OBJ-{tracking_id:04d}",
                    "class_name": profile.get("class_name", "object"),
                    "class_tracking_id": profile.get("class_tracking_id"),
                    "identity_status": profile.get("identity_status", "provisional"),
                    "similarity_score": round(sum(strongest) / len(strongest), 4),
                    "best_frame_score": round(float(candidate["best_score"]), 4),
                    "best_timestamp_seconds": candidate["best_timestamp_seconds"],
                    "best_frame_number": candidate["best_frame_number"],
                    "sample_count": len(candidate["scores"]),
                    "thumbnail_url": profile.get("thumbnail_url"),
                })
            ranked_target_matches.sort(key=lambda item: item["similarity_score"], reverse=True)
            target_search_summary = {
                "object_type": target_type,
                "model": "Open Model Zoo OSNet appearance re-identification",
                "candidate_count": len(ranked_target_matches),
                "results": ranked_target_matches[:5],
                "human_review_required": True,
                "message": "Candidates were compared with the reference during video analysis. Similarity scores are not proof of identity.",
            }

        summary = {
            "object_profiles": identity_profiles,
            "target_search": target_search_summary,
            "frames_analyzed": processed_frames,
            "total_detections": total_detections,
            "tracked_entities": annotated_tracks,
            "raw_tracker_ids": tracker.tracked_entity_count,
            "merged_track_fragments": merged_track_fragments,
            "identity_engine": "sequential profile registry + OSNet vehicle/person ReID + camera-motion compensation + multi-cue verification",
            "identity_registry": identity_registry_diagnostics,
            "vehicle_recognition": {
                **vehicle_recognizer.status(),
                "sampled_vehicle_crops": vehicle_dino_total,
                "max_samples_per_track": max_vehicle_dino_samples_per_track,
                "max_inferences_per_video": max_vehicle_dino_inferences,
            },
            "camera_motion_compensation": {
                "accepted_transforms": camera_compensator.accepted_transforms,
                "last_inlier_ratio": round(camera_compensator.last_transform_quality, 3),
            },
            "reidentification_models": reid_extractor.status(),
            "reid_sampling": {
                "interval_seconds": round(reid_sampling_interval_seconds, 3),
                "interval_frames": reid_sample_interval_frames,
                "max_samples_per_track": max_reid_samples_per_track,
                "tracks_sampled": len(reid_sample_count),
                "sampled_crops": sum(reid_sample_count.values()),
            },
            "tracking_model": "ByteTrack-style Kalman + class-refined association with camera-motion compensation",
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
"""Background video sampling and object-detection job processing."""
from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import shutil
import tempfile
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
from app.services.appwrite_storage import is_configured as appwrite_storage_is_configured, materialize_video, upload_media_asset
from app.services.object_detection import detect_objects
from app.services.object_tracking import ByteTrack, LOW_SCORE_THRESHOLD
from app.services.object_identity import (
    build_object_identity_profiles,
    extract_visual_attributes,
    save_track_thumbnail,
)
from app.services.reid_features import (
    REID_MAX_SAMPLES_PER_TRACK,
    ReIdFeatureExtractor,
    reid_sample_interval_seconds,
)
from app.services.vehicle_recognition import VehicleDINORecognizer
from app.services.camera_motion import CameraMotionCompensator, estimate_camera_motion
from app.services.object_reidentification import verify_tracklets_against_profile_registry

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
            "SELECT id, video_id, summary_json FROM analysis_jobs WHERE id = ?", (job_id,)
        ).fetchone()
        if job is None:
            logger.warning("Analysis job %s no longer exists", job_id)
            return
        video = connection.execute(
            "SELECT storage_path FROM videos WHERE id = ?", (job["video_id"],)
        ).fetchone()

    if video is None:
        raise FileNotFoundError("The source video record no longer exists.")
    job_options = json.loads(job["summary_json"]) if job["summary_json"] else {}
    target_config = job_options.get("target_search") if isinstance(job_options, dict) else None
    target_image_path = Path(target_config["reference_path"]) if isinstance(target_config, dict) and target_config.get("reference_path") else None
    target_type = str(target_config.get("object_type", "")) if isinstance(target_config, dict) else None
    try:
        with materialize_video(str(video["storage_path"])) as video_path:
            _run_job_with_video(
                job_id,
                video_path,
                video_id=str(job["video_id"]),
                target_image_path=target_image_path,
                target_type=target_type,
            )
    finally:
        if target_image_path is not None:
            reference_root = (DATA_DIR / "analysis" / "target-references").resolve()
            resolved_reference = target_image_path.resolve()
            if reference_root in resolved_reference.parents:
                resolved_reference.unlink(missing_ok=True)


def _run_job_with_video(
    job_id: str,
    video_path: Path,
    video_id: str | None = None,
    target_image_path: Path | None = None,
    target_type: str | None = None,
) -> None:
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
        camera_compensator = CameraMotionCompensator()
        previous_frame = None
        previous_detections: list[dict] = []
        reid_extractor = ReIdFeatureExtractor()
        target_reference_vector = None
        target_allowed_classes = {"person"} if target_type == "person" else {"car", "bus", "truck"} if target_type == "vehicle" else set()
        if target_image_path is not None and target_image_path.is_file() and target_allowed_classes:
            target_image = cv2.imread(str(target_image_path), cv2.IMREAD_COLOR)
            if target_image is None or target_image.size == 0:
                raise ValueError("The saved target reference image could not be decoded.")
            target_height, target_width = target_image.shape[:2]
            target_features = reid_extractor.extract(
                target_image, (0, 0, target_width, target_height),
                "person" if target_type == "person" else "car",
            )
            target_embedding = target_features.get("embedding")
            if not target_embedding:
                raise ValueError("Vision could not create an appearance embedding from the target reference image.")
            import numpy as np
            target_reference_vector = np.asarray(target_embedding, dtype=np.float32)
        target_candidate_scores: dict[int, dict] = {}
        vehicle_recognizer = VehicleDINORecognizer()
        vehicle_dino_samples: Counter[int] = Counter()
        vehicle_dino_total = 0
        max_vehicle_dino_samples_per_track = max(1, int(os.getenv('VISION_VEHICLE_DINO_MAX_SAMPLES_PER_TRACK', '3')))
        max_vehicle_dino_inferences = max(1, int(os.getenv('VISION_VEHICLE_DINO_MAX_INFERENCES', '120')))
        last_reid_frame: dict[int, int] = {}
        reid_sample_count: Counter[int] = Counter()
        # Spread up to twenty-four appearance samples across the clip. The
        # shorter interval gives brief fragments multiple embeddings while
        # the per-track cap retains coverage across long clips.
        reid_sampling_interval_seconds = reid_sample_interval_seconds(duration_seconds)
        reid_sample_interval_frames = max(1, int(round(fps * reid_sampling_interval_seconds)))
        max_reid_samples_per_track = REID_MAX_SAMPLES_PER_TRACK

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
            camera_transform, camera_quality = estimate_camera_motion(
                previous_frame,
                frame,
                previous_detections,
                detections,
            )
            detections = tracker.update(
                detections,
                delta_seconds=actual_sampling_interval,
                camera_motion=camera_transform if camera_quality > 0.0 else None,
            )
            camera_compensator.update(camera_transform, camera_quality)
            frame_height, frame_width = frame.shape[:2]
            for item in detections:
                tracking_id = int(item["tracking_id"])
                box = (item["x1"], item["y1"], item["x2"], item["y2"])
                appearance = extract_visual_attributes(
                    frame,
                    box,
                    str(item["class_name"]),
                    float(item["confidence"]),
                )
                identity_features = {
                    "embedding": None,
                    "embedding_model": None,
                    "colour_histogram": [],
                }
                vehicle_features = None
                if (
                    vehicle_recognizer.enabled
                    and str(item["class_name"]).casefold() in {"car", "bus", "truck"}
                    and vehicle_dino_samples[tracking_id] < max_vehicle_dino_samples_per_track
                    and vehicle_dino_total < max_vehicle_dino_inferences
                    and float(item["confidence"]) >= max(0.25, LOW_SCORE_THRESHOLD + 0.12)
                ):
                    vehicle_features = vehicle_recognizer.extract(frame, box)
                    vehicle_dino_samples[tracking_id] += 1
                    vehicle_dino_total += 1
                last_feature_frame = last_reid_frame.get(tracking_id)
                should_extract_embedding = (
                    float(item["confidence"]) >= max(0.20, LOW_SCORE_THRESHOLD + 0.10)
                    and (
                        last_feature_frame is None
                        or frame_number - last_feature_frame >= reid_sample_interval_frames
                    )
                ) and reid_sample_count[tracking_id] < max_reid_samples_per_track
                if should_extract_embedding:
                    identity_features = reid_extractor.extract(
                        frame,
                        box,
                        str(item["class_name"]),
                    )
                    last_reid_frame[tracking_id] = frame_number
                    reid_sample_count[tracking_id] += 1
                    if (
                        target_reference_vector is not None
                        and str(item["class_name"]).casefold() in target_allowed_classes
                        and identity_features.get("embedding")
                    ):
                        candidate_vector = np.asarray(identity_features["embedding"], dtype=np.float32)
                        similarity = float(np.dot(target_reference_vector, candidate_vector))
                        if math.isfinite(similarity):
                            candidate = target_candidate_scores.setdefault(
                                tracking_id,
                                {
                                    "scores": [],
                                    "best_score": -1.0,
                                    "best_timestamp_seconds": 0.0,
                                    "best_frame_number": frame_number,
                                },
                            )
                            candidate["scores"].append(similarity)
                            if similarity > candidate["best_score"]:
                                candidate["best_score"] = similarity
                                candidate["best_timestamp_seconds"] = round(frame_number / fps, 3)
                                candidate["best_frame_number"] = frame_number

                center_x = (float(item["x1"]) + float(item["x2"])) / 2.0
                center_y = (float(item["y1"]) + float(item["y2"])) / 2.0
                stable_x, stable_y = camera_compensator.stabilise_point(center_x, center_y)
                track_history.setdefault(tracking_id, []).append({
                    "frame_number": frame_number,
                    "class_name": item["class_name"],
                    "class_id": int(item["class_id"]),
                    "confidence": float(item["confidence"]),
                    "x1": float(item["x1"]),
                    "y1": float(item["y1"]),
                    "x2": float(item["x2"]),
                    "y2": float(item["y2"]),
                    "camera_center_x": stable_x,
                    "camera_center_y": stable_y,
                    "appearance": appearance,
                    "reid_embedding": identity_features.get("embedding"),
                    "embedding_model": identity_features.get("embedding_model"),
                    "colour_histogram": identity_features.get("colour_histogram", []),
                    "vehicle_recognition": vehicle_features or {},
                    "vehicle_dino_embedding": (vehicle_features or {}).get("reid_embedding"),
                })

            previous_frame = frame.copy()
            previous_detections = [
                {key: float(item[key]) for key in ("x1", "y1", "x2", "y2")}
                for item in detections
            ]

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

        annotated_video_path: str | None = None
        annotated_video_warning: str | None = None
        rendered_frame_count = 0
        annotated_video_note: str | None = None

        # Only confirmed tracklets are eligible for cross-fragment identity
        # matching. Appearance embeddings, camera-stabilised movement, temporal
        # continuity and class-family consistency decide whether they share an
        # Object ID. The underlying detector remains unchanged.
        confirmed_tracklets = filter_renderable_tracks(
            track_history,
            confidence_threshold=ANNOTATION_CONFIDENCE_THRESHOLD,
            minimum_observations=MIN_TRACK_OBSERVATIONS,
        )
        (
            reconciled_tracks, track_id_map, identity_metadata,
            merged_track_fragments, identity_registry_diagnostics,
        ) = verify_tracklets_against_profile_registry(confirmed_tracklets, fps=fps)
        renderable_tracks = filter_renderable_tracks(
            reconciled_tracks,
            confidence_threshold=ANNOTATION_CONFIDENCE_THRESHOLD,
            minimum_observations=MIN_TRACK_OBSERVATIONS,
        )
        annotated_tracks = len(renderable_tracks)

        # Rewrite the persisted detection rows so the timeline, profiles and MP4
        # all refer to the same canonical object and refined temporal class.
        canonical_classes = {
            canonical_id: (
                int(observations[0].get("class_id", -1)),
                str(observations[0].get("class_name", "object")),
            )
            for canonical_id, observations in renderable_tracks.items()
        }
        remapped_rows = []
        for original_id, canonical_id in track_id_map.items():
            if canonical_id not in canonical_classes:
                continue
            class_id, class_name = canonical_classes[canonical_id]
            remapped_rows.append((canonical_id, class_id, class_name, job_id, original_id))
        if remapped_rows:
            with get_connection() as connection:
                connection.executemany(
                    """UPDATE object_detections
                       SET tracking_id = ?, class_id = ?, class_name = ?
                       WHERE job_id = ? AND tracking_id = ?""",
                    remapped_rows,
                )

        # Profiles are per physical object, not per temporary ByteTrack ID.
        identity_profiles = build_object_identity_profiles(
            renderable_tracks,
            fps=fps,
            frame_width=frame_width,
            frame_height=frame_height,
            object_metadata=identity_metadata,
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
        use_appwrite_storage = appwrite_storage_is_configured()
        if use_appwrite_storage:
            # Keep generated output in the container's temporary workspace.
            # The Railway data volume can be nearly full because source videos
            # and application state no longer belong there.
            render_root = Path(tempfile.gettempdir()) / "vision-annotated"
        else:
            render_root = DATA_DIR / "analysis" / job_id
        render_root.mkdir(parents=True, exist_ok=True)

        minimum_free_bytes = int(source_size_bytes * 1.25) + 8 * 1024 * 1024
        free_bytes = shutil.disk_usage(render_root).free

        if free_bytes < minimum_free_bytes:
            storage_location = "temporary processing workspace" if use_appwrite_storage else "Railway volume"
            annotated_video_warning = (
                f"There is not enough free space in the {storage_location} to render the annotated video. "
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
            output_path = render_root / f"vision-{job_id}-annotated.mp4"
            try:
                def report_render_progress(rendered: int, total: int) -> None:
                    if total > 0:
                        render_progress = 90.0 + min(8.0, rendered / total * 8.0)
                        _set_job(
                            job_id,
                            progress=render_progress,
                            message=f"Rendering annotated video ({rendered}/{total} original frames)...",
                        )

                rendered_path, rendered_frame_count, annotated_video_note = render_annotated_video(
                    video_path,
                    output_path,
                    renderable_tracks,
                    progress_callback=report_render_progress,
                    confidence_threshold=ANNOTATION_CONFIDENCE_THRESHOLD,
                    minimum_observations=MIN_TRACK_OBSERVATIONS,
                    max_interpolation_gap_seconds=MAX_INTERPOLATION_GAP_SECONDS,
                )

                if use_appwrite_storage:
                    file_id = upload_media_asset(
                        rendered_path,
                        video_id=video_id or job_id,
                        filename=f"vision-{job_id}-annotated.mp4",
                        content_type="video/mp4",
                        asset_type="annotated_video",
                        created_at=_now(),
                    )
                    annotated_video_path = f"appwrite://{file_id}"
                    rendered_path.unlink(missing_ok=True)
                else:
                    annotated_video_path = str(rendered_path)

                logger.info(
                    "Rendered annotated video for job %s: %s frames, %s tracked IDs; storage=%s",
                    job_id,
                    rendered_frame_count,
                    tracker.tracked_entity_count,
                    "Appwrite" if use_appwrite_storage else "Railway",
                )
            except Exception as error:
                logger.exception("Could not render or store annotated video for job %s", job_id)
                annotated_video_warning = str(error)[:1000]
                annotated_video_path = None
                if use_appwrite_storage:
                    output_path.unlink(missing_ok=True)
        target_search_summary = None
        if target_reference_vector is not None:
            profiles_by_tracking_id = {
                int(profile.get("tracking_id", -1)): profile
                for profile in identity_profiles
                if isinstance(profile, dict) and profile.get("tracking_id") is not None
            }
            ranked_target_matches = []
            for tracking_id, candidate in target_candidate_scores.items():
                profile = profiles_by_tracking_id.get(tracking_id)
                if profile is None or not candidate["scores"]:
                    continue
                strongest = sorted(candidate["scores"], reverse=True)[:3]
                ranked_target_matches.append({
                    "tracking_id": tracking_id,
                    "object_id": profile.get("object_id") or f"OBJ-{tracking_id:04d}",
                    "class_name": profile.get("class_name", "object"),
                    "class_tracking_id": profile.get("class_tracking_id"),
                    "identity_status": profile.get("identity_status", "provisional"),
                    "similarity_score": round(sum(strongest) / len(strongest), 4),
                    "best_frame_score": round(float(candidate["best_score"]), 4),
                    "best_timestamp_seconds": candidate["best_timestamp_seconds"],
                    "best_frame_number": candidate["best_frame_number"],
                    "sample_count": len(candidate["scores"]),
                    "thumbnail_url": profile.get("thumbnail_url"),
                })
            ranked_target_matches.sort(key=lambda item: item["similarity_score"], reverse=True)
            target_search_summary = {
                "object_type": target_type,
                "model": "Open Model Zoo OSNet appearance re-identification",
                "candidate_count": len(ranked_target_matches),
                "results": ranked_target_matches[:5],
                "human_review_required": True,
                "message": "Candidates were compared with the reference during video analysis. Similarity scores are not proof of identity.",
            }

        summary = {
            "object_profiles": identity_profiles,
            "target_search": target_search_summary,
            "frames_analyzed": processed_frames,
            "total_detections": total_detections,
            "tracked_entities": annotated_tracks,
            "raw_tracker_ids": tracker.tracked_entity_count,
            "merged_track_fragments": merged_track_fragments,
            "identity_engine": "sequential profile registry + OSNet vehicle/person ReID + camera-motion compensation + multi-cue verification",
            "identity_registry": identity_registry_diagnostics,
            "vehicle_recognition": {
                **vehicle_recognizer.status(),
                "sampled_vehicle_crops": vehicle_dino_total,
                "max_samples_per_track": max_vehicle_dino_samples_per_track,
                "max_inferences_per_video": max_vehicle_dino_inferences,
            },
            "camera_motion_compensation": {
                "accepted_transforms": camera_compensator.accepted_transforms,
                "last_inlier_ratio": round(camera_compensator.last_transform_quality, 3),
            },
            "reidentification_models": reid_extractor.status(),
            "reid_sampling": {
                "interval_seconds": round(reid_sampling_interval_seconds, 3),
                "interval_frames": reid_sample_interval_frames,
                "max_samples_per_track": max_reid_samples_per_track,
                "tracks_sampled": len(reid_sample_count),
                "sampled_crops": sum(reid_sample_count.values()),
            },
            "tracking_model": "ByteTrack-style Kalman + class-refined association with camera-motion compensation",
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
    finally:
        # Reference images are temporary processing inputs, not permanent media.
        try:
            with get_connection() as connection:
                row = connection.execute(
                    "SELECT summary_json FROM analysis_jobs WHERE id = ?", (job_id,)
                ).fetchone()
            options = json.loads(row["summary_json"]) if row and row["summary_json"] else {}
            target = options.get("target_search") if isinstance(options, dict) else None
            raw_path = target.get("reference_path") if isinstance(target, dict) else None
            if raw_path:
                reference_path = Path(raw_path).resolve()
                reference_root = (DATA_DIR / "analysis" / "target-references").resolve()
                if reference_root in reference_path.parents:
                    reference_path.unlink(missing_ok=True)
        except Exception:
            logger.warning("Could not clean up target reference for job %s", job_id, exc_info=True)
