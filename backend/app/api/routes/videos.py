"""Video upload, resumable chunk upload and object-detection job endpoints."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import tempfile
from datetime import UTC, datetime

import cv2
import numpy as np
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import APIRouter, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from app.schemas.video import (
    AnalysisJobRead,
    AnalysisSummary,
    ObjectDetectionRead,
    ObjectIdentityRead,
    VideoRead,
    VideoUploadInit,
    VideoUploadSessionRead,
)
from app.services.analysis_queue import (
    MAX_ACTIVE_ANALYSIS_JOBS,
    enqueue_analysis_job,
    worker_is_running,
)
from app.services.annotated_video import (
    ANNOTATION_CONFIDENCE_THRESHOLD,
    MAX_INTERPOLATION_GAP_SECONDS,
    MIN_TRACK_OBSERVATIONS,
    TRACK_VISIBLE_CONFIDENCE_THRESHOLD,
    filter_renderable_tracks,
    render_annotated_video,
)
from app.services.database import DATA_DIR, cleanup_stale_upload_sessions, count_active_analysis_jobs, get_connection
from app.services.reid_features import ReIdFeatureExtractor
from app.services.appwrite_storage import MAX_FILE_BYTES as APPWRITE_MAX_FILE_BYTES, is_configured as appwrite_is_configured, upload_video as upload_video_to_appwrite, download_video as download_appwrite_video, upload_video_chunk as upload_appwrite_video_chunk, is_video_chunk_uploaded as is_appwrite_video_chunk_uploaded, record_video_metadata as record_appwrite_video_metadata, delete_video_upload as delete_appwrite_video_upload, materialize_video, upload_media_asset

router = APIRouter(prefix="/videos", tags=["videos"])
logger = logging.getLogger(__name__)
UPLOAD_DIR = Path(os.getenv("VISION_UPLOAD_DIR", "data/uploads"))
UPLOAD_TEMP_DIR = Path(os.getenv("VISION_UPLOAD_TEMP_DIR", str(DATA_DIR / "upload_sessions")))
MAX_UPLOAD_BYTES = min(int(os.getenv("VISION_MAX_UPLOAD_BYTES", str(500 * 1024 * 1024))), APPWRITE_MAX_FILE_BYTES) if appwrite_is_configured() else int(os.getenv("VISION_MAX_UPLOAD_BYTES", str(500 * 1024 * 1024)))
CHUNK_SIZE = min(max(256 * 1024, int(os.getenv("VISION_UPLOAD_CHUNK_BYTES", str(5 * 1024 * 1024 if appwrite_is_configured() else 2 * 1024 * 1024)))), 5 * 1024 * 1024) if appwrite_is_configured() else max(256 * 1024, int(os.getenv("VISION_UPLOAD_CHUNK_BYTES", str(2 * 1024 * 1024))))
UPLOAD_DISK_RESERVE_BYTES = max(16 * 1024 * 1024, int(os.getenv("VISION_UPLOAD_DISK_RESERVE_BYTES", str(16 * 1024 * 1024))))
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".webm"}
MAX_RETURNED_DETECTIONS = 500
DIRECT_UPLOAD_CHUNK_SIZE = 1024 * 1024


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _safe_filename(filename: str) -> str:
    return Path(filename.replace("\\", "/")).name[:255] or "video"


def _validate_filename(filename: str) -> tuple[str, str]:
    original_name = _safe_filename(filename)
    extension = Path(original_name).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Unsupported video format")
    return original_name, extension


def _confirmed_target_match_results(summary_data: dict | None) -> list[dict]:
    """Return only verified tracking identities from a saved target-search result."""
    if not isinstance(summary_data, dict):
        return []
    target_search = summary_data.get("target_search")
    results = target_search.get("results") if isinstance(target_search, dict) else None
    if not isinstance(results, list):
        return []
    confirmed_results = [
        result for result in results
        if isinstance(result, dict) and result.get("identity_status") == "verified"
    ][:5]
    target_search["results"] = confirmed_results
    # Old saved jobs may have counted provisional candidates in this field.
    target_search["candidate_count"] = len(confirmed_results)
    return confirmed_results


def _target_match_profiles(summary_data: dict | None) -> list[dict]:
    """Return only profiles attached to the five ranked target-search results.

    Also filters historical jobs created before profile generation was limited
    to the top matches.
    """
    if not isinstance(summary_data, dict):
        return []
    results = _confirmed_target_match_results(summary_data)
    profiles = summary_data.get("object_profiles")
    if not isinstance(profiles, list):
        return []

    profiles_by_id: dict[int, dict] = {}
    for profile in profiles:
        if not isinstance(profile, dict) or profile.get("identity_status") != "verified":
            continue
        try:
            profiles_by_id[int(profile.get("tracking_id", -1))] = profile
        except (TypeError, ValueError):
            continue

    matched_profiles = []
    seen_tracking_ids: set[int] = set()
    for result in results[:5]:
        if not isinstance(result, dict):
            continue
        try:
            tracking_id = int(result.get("tracking_id", -1))
        except (TypeError, ValueError):
            continue
        profile = profiles_by_id.get(tracking_id)
        if profile is not None and tracking_id not in seen_tracking_ids:
            matched_profiles.append(profile)
            seen_tracking_ids.add(tracking_id)
    return matched_profiles

def _expose_target_match_clip_urls(job_id: str, summary_data: dict | None) -> dict | None:
    """Expose clip URLs for top-five results without leaking storage identifiers."""
    if not isinstance(summary_data, dict):
        return summary_data
    results = _confirmed_target_match_results(summary_data)
    target_search = summary_data.get("target_search")
    for index, result in enumerate(results):
        storage_path = result.pop("clip_storage_path", None)
        if index < 5 and storage_path:
            try:
                tracking_id = int(result.get("tracking_id", -1))
            except (TypeError, ValueError):
                continue
            result["match_clip_url"] = f"/api/v1/videos/jobs/{job_id}/matches/{tracking_id}/clip"
    return summary_data


def _target_match_clip_storage_path(job_id: str, tracking_id: int) -> str:
    """Find a clip only when it belongs to one of the job's five ranked matches."""
    with get_connection() as connection:
        row = connection.execute(
            "SELECT summary_json FROM analysis_jobs WHERE id = ?", (job_id,)
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Analysis job not found")
    summary_data = json.loads(row["summary_json"]) if row["summary_json"] else {}
    target_search = summary_data.get("target_search")
    results = target_search.get("results") if isinstance(target_search, dict) else None
    if not isinstance(results, list):
        raise HTTPException(status_code=404, detail="No target-match clips are available for this job")
    for result in results[:5]:
        if not isinstance(result, dict):
            continue
        try:
            result_tracking_id = int(result.get("tracking_id", -1))
        except (TypeError, ValueError):
            continue
        if (
            result_tracking_id == tracking_id
            and result.get("identity_status") == "verified"
            and result.get("clip_storage_path")
        ):
            return str(result["clip_storage_path"])
    raise HTTPException(status_code=404, detail="The annotated clip for this match is not available")


def _read_analysis_job(job_id: str) -> AnalysisJobRead:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT * FROM analysis_jobs WHERE id = ?", (job_id,)
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Analysis job not found")

        detection_rows = connection.execute(
            """SELECT frame_number, timestamp_seconds, tracking_id, class_id, class_name,
                      confidence, x1, y1, x2, y2
               FROM object_detections
               WHERE job_id = ?
                 AND confidence >= ?
                 AND tracking_id IN (
                     SELECT tracking_id
                     FROM object_detections
                     WHERE job_id = ?
                     GROUP BY tracking_id
                     HAVING COUNT(*) >= ?
                        AND MAX(CASE WHEN confidence >= ? THEN 1 ELSE 0 END) = 1
                 )
               ORDER BY timestamp_seconds ASC, confidence DESC
               LIMIT ?""",
            (
                job_id,
                TRACK_VISIBLE_CONFIDENCE_THRESHOLD,
                job_id,
                MIN_TRACK_OBSERVATIONS,
                ANNOTATION_CONFIDENCE_THRESHOLD,
                MAX_RETURNED_DETECTIONS,
            ),
        ).fetchall()
        confirmed_track_rows = connection.execute(
            """SELECT tracking_id, class_id, MIN(frame_number) AS first_frame
               FROM object_detections
               WHERE job_id = ?
               GROUP BY tracking_id, class_id
               HAVING COUNT(*) >= ?
                  AND MAX(CASE WHEN confidence >= ? THEN 1 ELSE 0 END) = 1
               ORDER BY class_id ASC, first_frame ASC, tracking_id ASC""",
            (job_id, MIN_TRACK_OBSERVATIONS, ANNOTATION_CONFIDENCE_THRESHOLD),
        ).fetchall()

    # Keep the persistent global IDs internal, but expose class-local numbers
    # in API results so a car sequence starts at CAR #1 regardless of people,
    # dogs, or other classes encountered earlier in the clip.
    class_track_numbers: dict[tuple[int, int], int] = {}
    next_class_number: dict[int, int] = {}
    for track in confirmed_track_rows:
        class_id = int(track["class_id"])
        next_class_number[class_id] = next_class_number.get(class_id, 0) + 1
        class_track_numbers[(class_id, int(track["tracking_id"]))] = next_class_number[class_id]

    summary_data = json.loads(row["summary_json"]) if row["summary_json"] else None
    summary_data = _expose_target_match_clip_urls(job_id, summary_data)
    object_profiles_data = _target_match_profiles(summary_data)
    object_profiles = [ObjectIdentityRead(**profile) for profile in object_profiles_data]
    summary = AnalysisSummary(**summary_data) if summary_data else None
    appearance_search_job = bool(
        isinstance(summary_data, dict) and isinstance(summary_data.get("target_search"), dict)
    )
    preview_path = Path(row["preview_path"]) if row["preview_path"] else None
    preview_url = (
        f"/api/v1/videos/jobs/{job_id}/preview"
        if preview_path and preview_path.is_file()
        else None
    )
    annotated_storage_path = str(row["annotated_video_path"] or "")
    if appearance_search_job:
        annotated_video_available = False
    elif annotated_storage_path.startswith("appwrite://"):
        annotated_video_available = True
    else:
        annotated_path = Path(annotated_storage_path) if annotated_storage_path else None
        annotated_video_available = bool(annotated_path and annotated_path.is_file())
    annotated_video_url = (
        f"/api/v1/videos/jobs/{job_id}/annotated-video"
        if annotated_video_available
        else None
    )
    annotated_video_download_url = (
        f"/api/v1/videos/jobs/{job_id}/annotated-video/download"
        if annotated_video_available
        else None
    )
    detections = []
    for item in detection_rows:
        detection = dict(item)
        detection["class_tracking_id"] = class_track_numbers.get(
            (int(item["class_id"]), int(item["tracking_id"]))
        )
        detections.append(ObjectDetectionRead(**detection))

    return AnalysisJobRead(
        id=row["id"],
        video_id=row["video_id"],
        status=row["status"],
        created_at=datetime.fromisoformat(row["created_at"]),
        message=row["message"] or "Analysis job created.",
        progress=float(row["progress"] or 0),
        processed_frames=int(row["processed_frames"] or 0),
        total_frames=int(row["total_frames"] or 0),
        detection_count=int(row["detection_count"] or 0),
        duration_seconds=row["duration_seconds"],
        model_name=row["model_name"],
        summary=summary,
        detections=detections,
        object_profiles=object_profiles,
        detections_truncated=len(detection_rows) >= MAX_RETURNED_DETECTIONS,
        preview_url=preview_url,
        annotated_video_url=annotated_video_url,
        annotated_video_download_url=annotated_video_download_url,
        error=row["error"],
    )


@router.post("/uploads", response_model=VideoUploadSessionRead, status_code=status.HTTP_201_CREATED)
async def create_video_upload(payload: VideoUploadInit) -> VideoUploadSessionRead:
    """Create a resumable upload session; Appwrite uploads are streamed directly to cloud storage."""
    filename, _ = _validate_filename(payload.filename)
    if payload.size_bytes > MAX_UPLOAD_BYTES:
        limit_mb = MAX_UPLOAD_BYTES // 1_000_000
        detail = f"Video exceeds the current {limit_mb} MB storage limit." if appwrite_is_configured() else "Video exceeds the upload size limit"
        raise HTTPException(status_code=413, detail=detail)
    if payload.size_bytes <= 0:
        raise HTTPException(status_code=400, detail="The uploaded video is empty")

    expired_upload_ids = cleanup_stale_upload_sessions(
        max_age_hours=max(1, int(os.getenv("VISION_UPLOAD_SESSION_TTL_HOURS", "24")))
    )
    for expired_upload_id in expired_upload_ids:
        shutil.rmtree(UPLOAD_TEMP_DIR / expired_upload_id, ignore_errors=True)
        if appwrite_is_configured():
            await asyncio.to_thread(delete_appwrite_video_upload, expired_upload_id)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    upload_id = str(uuid4())
    expected_chunks = (payload.size_bytes + CHUNK_SIZE - 1) // CHUNK_SIZE
    created_at = _utc_now().isoformat()
    upload_dir = UPLOAD_TEMP_DIR / upload_id
    if not appwrite_is_configured():
        upload_dir.mkdir(parents=True, exist_ok=False)

    try:
        with get_connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if not appwrite_is_configured():
                reserved_bytes = connection.execute(
                    """SELECT COALESCE(SUM(
                           session.size_bytes - COALESCE(
                               (SELECT SUM(chunk.size_bytes)
                                FROM upload_chunks AS chunk
                                WHERE chunk.upload_id = session.id),
                               0
                           )
                       ), 0) AS total
                       FROM upload_sessions AS session"""
                ).fetchone()["total"]
                available_free_bytes = shutil.disk_usage(DATA_DIR).free
                required_free_bytes = (
                    int(reserved_bytes)
                    + payload.size_bytes
                    + CHUNK_SIZE
                    + UPLOAD_DISK_RESERVE_BYTES
                )
                if available_free_bytes < required_free_bytes:
                    available_mb = available_free_bytes // (1024 * 1024)
                    required_mb = required_free_bytes // (1024 * 1024)
                    raise HTTPException(
                        status_code=507,
                        detail=(
                            f"Not enough storage for this upload. Available: {available_mb} MB; "
                            f"required including existing reservations and safety reserve: {required_mb} MB."
                        ),
                    )
            connection.execute(
                """INSERT INTO upload_sessions
                   (id, filename, content_type, size_bytes, chunk_size, expected_chunks, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    upload_id,
                    filename,
                    payload.content_type or "application/octet-stream",
                    payload.size_bytes,
                    CHUNK_SIZE,
                    expected_chunks,
                    created_at,
                ),
            )
    except Exception:
        shutil.rmtree(upload_dir, ignore_errors=True)
        raise

    return VideoUploadSessionRead(
        upload_id=upload_id,
        chunk_size=CHUNK_SIZE,
        expected_chunks=expected_chunks,
    )

@router.put("/uploads/{upload_id}/chunks/{chunk_index}", status_code=status.HTTP_204_NO_CONTENT)
async def upload_video_chunk(upload_id: UUID, chunk_index: int, request: Request) -> Response:
    """Forward cloud-backed chunks to Appwrite; use local staging only in fallback mode."""
    upload_key = str(upload_id)
    with get_connection() as connection:
        session = connection.execute(
            "SELECT * FROM upload_sessions WHERE id = ?", (upload_key,)
        ).fetchone()
    if session is None:
        raise HTTPException(status_code=404, detail="Upload session not found")

    expected_chunks = int(session["expected_chunks"])
    if chunk_index < 0 or chunk_index >= expected_chunks:
        raise HTTPException(status_code=400, detail="Invalid upload chunk index")

    chunk_size = int(session["chunk_size"])
    expected_size = min(
        chunk_size,
        int(session["size_bytes"]) - chunk_index * chunk_size,
    )

    if appwrite_is_configured():
        with get_connection() as connection:
            existing = connection.execute(
                "SELECT size_bytes FROM upload_chunks WHERE upload_id = ? AND chunk_index = ?",
                (upload_key, chunk_index),
            ).fetchone()
        if existing is not None:
            if int(existing["size_bytes"]) != expected_size:
                raise HTTPException(status_code=409, detail="The stored upload chunk has an invalid size.")
            return Response(status_code=status.HTTP_204_NO_CONTENT)

        body = bytearray()
        received = 0
        async for block in request.stream():
            if not block:
                continue
            received += len(block)
            if received > expected_size:
                raise HTTPException(status_code=413, detail="Upload chunk exceeds its expected size")
            body.extend(block)

        if received != expected_size:
            raise HTTPException(
                status_code=400,
                detail=f"Incomplete upload chunk: expected {expected_size} bytes, received {received}",
            )

        chunk_start = chunk_index * chunk_size
        try:
            await asyncio.to_thread(
                upload_appwrite_video_chunk,
                upload_key,
                bytes(body),
                filename=session["filename"],
                content_type=session["content_type"],
                start=chunk_start,
                total_size=int(session["size_bytes"]),
            )
        except Exception as error:
            logger.exception(
                "Appwrite rejected video upload chunk %s for upload %s",
                chunk_index,
                upload_key,
            )
            already_uploaded = await asyncio.to_thread(
                is_appwrite_video_chunk_uploaded,
                upload_key,
                chunk_index,
            )
            if not already_uploaded:
                raise HTTPException(
                    status_code=502,
                    detail="Cloud storage could not accept this video part. Please retry the upload.",
                ) from error

        with get_connection() as connection:
            connection.execute(
                """INSERT INTO upload_chunks (upload_id, chunk_index, size_bytes, created_at)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(upload_id, chunk_index)
                   DO UPDATE SET size_bytes = excluded.size_bytes, created_at = excluded.created_at""",
                (upload_key, chunk_index, received, _utc_now().isoformat()),
            )
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    upload_dir = UPLOAD_TEMP_DIR / upload_key
    upload_dir.mkdir(parents=True, exist_ok=True)
    temporary_path = upload_dir / f"{chunk_index}.tmp"
    destination = upload_dir / f"{chunk_index}.chunk"
    received = 0

    try:
        with temporary_path.open("wb") as output:
            async for block in request.stream():
                if not block:
                    continue
                received += len(block)
                if received > expected_size:
                    raise HTTPException(status_code=413, detail="Upload chunk exceeds its expected size")
                output.write(block)

        if received != expected_size:
            raise HTTPException(
                status_code=400,
                detail=f"Incomplete upload chunk: expected {expected_size} bytes, received {received}",
            )

        temporary_path.replace(destination)
        with get_connection() as connection:
            connection.execute(
                """INSERT INTO upload_chunks (upload_id, chunk_index, size_bytes, created_at)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(upload_id, chunk_index)
                   DO UPDATE SET size_bytes = excluded.size_bytes, created_at = excluded.created_at""",
                (upload_key, chunk_index, received, _utc_now().isoformat()),
            )
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    return Response(status_code=status.HTTP_204_NO_CONTENT)

def _finalize_upload(upload_id: str) -> VideoRead:
    with get_connection() as connection:
        session = connection.execute(
            "SELECT * FROM upload_sessions WHERE id = ?", (upload_id,)
        ).fetchone()
        if session is None:
            raise HTTPException(status_code=404, detail="Upload session not found")
        chunk_rows = connection.execute(
            "SELECT chunk_index, size_bytes FROM upload_chunks WHERE upload_id = ? ORDER BY chunk_index",
            (upload_id,),
        ).fetchall()

    expected_chunks = int(session["expected_chunks"])
    if len(chunk_rows) != expected_chunks:
        raise HTTPException(
            status_code=409,
            detail=f"Upload is incomplete: received {len(chunk_rows)} of {expected_chunks} chunks",
        )

    if appwrite_is_configured():
        expected_total = int(session["size_bytes"])
        received_total = sum(int(item["size_bytes"]) for item in chunk_rows)
        if received_total != expected_total:
            raise HTTPException(
                status_code=409,
                detail=f"Upload size mismatch: expected {expected_total} bytes, received {received_total}.",
            )

        filename, _ = _validate_filename(session["filename"])
        video_id = upload_id
        created_at = session["created_at"]
        storage_path = f"appwrite://{upload_id}"
        try:
            record_appwrite_video_metadata(
                upload_id,
                video_id=video_id,
                filename=filename,
                content_type=session["content_type"],
                size_bytes=received_total,
                created_at=created_at,
            )
            with get_connection() as connection:
                connection.execute(
                    """INSERT OR IGNORE INTO videos
                       (id, filename, storage_path, content_type, size_bytes, created_at)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        video_id,
                        filename,
                        storage_path,
                        session["content_type"],
                        received_total,
                        created_at,
                    ),
                )
                saved = connection.execute(
                    "SELECT storage_path FROM videos WHERE id = ?", (video_id,)
                ).fetchone()
                if saved is None or saved["storage_path"] != storage_path:
                    raise RuntimeError("The local video record conflicts with this cloud upload.")
                connection.execute("DELETE FROM upload_sessions WHERE id = ?", (upload_id,))

            return VideoRead(
                id=video_id,
                filename=filename,
                content_type=session["content_type"],
                size_bytes=received_total,
                created_at=datetime.fromisoformat(created_at),
            )
        except HTTPException:
            raise
        except Exception as error:
            raise HTTPException(
                status_code=502,
                detail="Cloud storage could not finalize this video. Retry finalizing the upload.",
            ) from error

    upload_dir = UPLOAD_TEMP_DIR / upload_id
    filename, extension = _validate_filename(session["filename"])
    expected_total = int(session["size_bytes"])
    chunk_size = int(session["chunk_size"])
    chunk_paths: list[Path] = []

    # Validate every chunk before assembly. Missing/corrupt chunks remain resumable.
    for index in range(expected_chunks):
        chunk_path = upload_dir / f"{index}.chunk"
        expected_chunk_size = min(chunk_size, expected_total - index * chunk_size)
        if not chunk_path.is_file() or chunk_path.stat().st_size != expected_chunk_size:
            # The chunk receipt exists, so this is not a normal incomplete
            # upload; the session was damaged (for example, by a crash during
            # assembly). Delete it instead of leaving an unfinishable session.
            with get_connection() as connection:
                connection.execute("DELETE FROM upload_sessions WHERE id = ?", (upload_id,))
            shutil.rmtree(upload_dir, ignore_errors=True)
            raise HTTPException(
                status_code=409,
                detail=f"Upload chunk {index} is damaged. Start a new upload.",
            )
        chunk_paths.append(chunk_path)

    video_id = str(uuid4())
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    destination = UPLOAD_DIR / f"{video_id}{extension}"
    temporary_destination = upload_dir / "assembling.tmp"
    written_total = 0

    try:
        # Each source chunk is removed immediately after its bytes reach the
        # assembly file. Peak extra disk usage is therefore approximately one
        # chunk rather than another complete copy of the video.
        with temporary_destination.open("wb") as output:
            for chunk_path in chunk_paths:
                with chunk_path.open("rb") as chunk_file:
                    while block := chunk_file.read(1024 * 1024):
                        written_total += len(block)
                        output.write(block)
                output.flush()
                chunk_path.unlink()

        if written_total != expected_total:
            raise RuntimeError(
                f"Upload size mismatch: expected {expected_total}, assembled {written_total}"
            )

        temporary_destination.replace(destination)
        created_at = _utc_now().isoformat()
        storage_path = str(destination)
        if appwrite_is_configured():
            file_id = upload_video_to_appwrite(destination, video_id=video_id, filename=filename, content_type=session["content_type"], size_bytes=written_total, created_at=created_at)
            storage_path = f"appwrite://{file_id}"
            destination.unlink(missing_ok=True)
        with get_connection() as connection:
            connection.execute(
                """INSERT INTO videos
                   (id, filename, storage_path, content_type, size_bytes, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    video_id,
                    filename,
                    storage_path,
                    session["content_type"],
                    written_total,
                    created_at,
                ),
            )
            connection.execute("DELETE FROM upload_sessions WHERE id = ?", (upload_id,))

        shutil.rmtree(upload_dir, ignore_errors=True)
        return VideoRead(
            id=video_id,
            filename=filename,
            content_type=session["content_type"],
            size_bytes=written_total,
            created_at=datetime.fromisoformat(created_at),
        )
    except Exception:
        temporary_destination.unlink(missing_ok=True)
        destination.unlink(missing_ok=True)
        # Some source chunks may already have been deleted. Remove the session
        # so the client cannot be left with an upload that can never complete.
        try:
            with get_connection() as connection:
                connection.execute("DELETE FROM upload_sessions WHERE id = ?", (upload_id,))
        except Exception:
            pass
        shutil.rmtree(upload_dir, ignore_errors=True)
        raise


@router.post("/uploads/{upload_id}/complete", response_model=VideoRead, status_code=status.HTTP_201_CREATED)
async def complete_video_upload(upload_id: UUID) -> VideoRead:
    """Verify all chunks and atomically assemble the uploaded video."""
    return await asyncio.to_thread(_finalize_upload, str(upload_id))


@router.delete("/uploads/{upload_id}", status_code=status.HTTP_204_NO_CONTENT)
async def cancel_video_upload(upload_id: UUID) -> Response:
    upload_key = str(upload_id)
    if appwrite_is_configured():
        await asyncio.to_thread(delete_appwrite_video_upload, upload_key)
    with get_connection() as connection:
        connection.execute("DELETE FROM upload_sessions WHERE id = ?", (upload_key,))
    shutil.rmtree(UPLOAD_TEMP_DIR / upload_key, ignore_errors=True)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("", response_model=VideoRead, status_code=status.HTTP_201_CREATED)
async def upload_video(file: UploadFile = File(...)) -> VideoRead:
    """Legacy multipart upload; the browser uses chunking to avoid proxy timeouts."""
    original_name, extension = _validate_filename(file.filename or "video")
    video_id = str(uuid4())
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    destination = UPLOAD_DIR / f"{video_id}{extension}"
    total_bytes = 0

    try:
        with destination.open("wb") as output:
            while chunk := await file.read(DIRECT_UPLOAD_CHUNK_SIZE):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Video exceeds the upload size limit")
                output.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="The uploaded video is empty")
        if appwrite_is_configured() and total_bytes > APPWRITE_MAX_FILE_BYTES:
            raise HTTPException(status_code=413, detail=f"Videos must be {APPWRITE_MAX_FILE_BYTES // 1_000_000} MB or smaller while using Appwrite storage.")

        created_at = _utc_now().isoformat()
        content_type = file.content_type or "application/octet-stream"
        storage_path = str(destination)
        if appwrite_is_configured():
            file_id = upload_video_to_appwrite(destination, video_id=video_id, filename=original_name, content_type=content_type, size_bytes=total_bytes, created_at=created_at)
            storage_path = f"appwrite://{file_id}"
            destination.unlink(missing_ok=True)
        with get_connection() as connection:
            connection.execute(
                """INSERT INTO videos
                   (id, filename, storage_path, content_type, size_bytes, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (video_id, original_name, storage_path, content_type, total_bytes, created_at),
            )
        return VideoRead(
            id=video_id,
            filename=original_name,
            content_type=content_type,
            size_bytes=total_bytes,
            created_at=datetime.fromisoformat(created_at),
        )
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    finally:
        await file.close()


@router.get("", response_model=list[VideoRead])
async def list_videos() -> list[VideoRead]:
    """List uploaded video metadata."""
    with get_connection() as connection:
        rows = connection.execute(
            "SELECT id, filename, content_type, size_bytes, created_at FROM videos ORDER BY created_at DESC"
        ).fetchall()
    return [VideoRead(**dict(row)) for row in rows]


@router.post(
    "/{video_id}/analysis",
    response_model=AnalysisJobRead,
    status_code=status.HTTP_202_ACCEPTED,
)
async def request_analysis(video_id: str) -> AnalysisJobRead:
    """Queue an asynchronous object-detection job on the single bounded worker."""
    if not worker_is_running():
        raise HTTPException(status_code=503, detail="The analysis worker is starting. Please retry shortly.")

    if count_active_analysis_jobs() >= MAX_ACTIVE_ANALYSIS_JOBS:
        raise HTTPException(
            status_code=429,
            detail="Vision is at its analysis capacity. Try again when a current job finishes.",
            headers={"Retry-After": "30"},
        )

    with get_connection() as connection:
        video = connection.execute("SELECT id FROM videos WHERE id = ?", (video_id,)).fetchone()
        if video is None:
            raise HTTPException(status_code=404, detail="Video not found")
        job_id = str(uuid4())
        created_at = _utc_now().isoformat()
        message = "Video received. Object detection is queued."
        connection.execute(
            """INSERT INTO analysis_jobs
               (id, video_id, status, created_at, progress, message)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (job_id, video_id, "queued", created_at, 0.0, message),
        )

    if not await enqueue_analysis_job(job_id):
        with get_connection() as connection:
            connection.execute(
                """UPDATE analysis_jobs SET status = 'failed',
                   message = 'The analysis queue is unavailable. Please retry.',
                   error = 'Could not enqueue the analysis job.',
                   completed_at = ? WHERE id = ?""",
                (_utc_now().isoformat(), job_id),
            )
        raise HTTPException(status_code=503, detail="The analysis queue is full. Please retry shortly.")

    return _read_analysis_job(job_id)


@router.post(
    "/{video_id}/target-analysis",
    response_model=AnalysisJobRead,
    status_code=status.HTTP_202_ACCEPTED,
)
async def request_target_analysis(
    video_id: str,
    target_image: UploadFile = File(...),
    object_type: str = Form("person"),
) -> AnalysisJobRead:
    """Queue video analysis with a reference image available to the worker from frame one."""
    selected_type = object_type.strip().casefold()
    if selected_type not in {"person", "vehicle"}:
        raise HTTPException(status_code=422, detail="Choose either Person or Vehicle.")
    if target_image.content_type and not target_image.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Upload a reference image, not a video or document.")
    image_bytes = await target_image.read(MAX_OBJECT_REFERENCE_IMAGE_BYTES + 1)
    await target_image.close()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="The reference image is empty.")
    if len(image_bytes) > MAX_OBJECT_REFERENCE_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="The reference image must be 15 MB or smaller.")
    decoded = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None or decoded.size == 0:
        raise HTTPException(status_code=415, detail="The reference file is not a supported image. Use JPG, PNG or WEBP.")
    height, width = decoded.shape[:2]
    if min(height, width) < 20 or max(height, width) > 8192:
        raise HTTPException(status_code=422, detail="The reference image dimensions are not suitable. Use a clear image at least 20 pixels wide and high.")
    if not worker_is_running():
        raise HTTPException(status_code=503, detail="The analysis worker is starting. Please retry shortly.")
    if count_active_analysis_jobs() >= MAX_ACTIVE_ANALYSIS_JOBS:
        raise HTTPException(status_code=429, detail="Vision is at its analysis capacity. Try again when a current job finishes.", headers={"Retry-After": "30"})
    job_id = str(uuid4())
    reference_dir = DATA_DIR / "analysis" / "target-references"
    reference_dir.mkdir(parents=True, exist_ok=True)
    reference_path = reference_dir / (job_id + ".jpg")
    if not cv2.imwrite(str(reference_path), decoded):
        raise HTTPException(status_code=500, detail="Vision could not save the target reference for analysis.")
    try:
        with get_connection() as connection:
            video = connection.execute("SELECT id FROM videos WHERE id = ?", (video_id,)).fetchone()
            if video is None:
                raise HTTPException(status_code=404, detail="Video not found")
            created_at = _utc_now().isoformat()
            message = "Target reference saved. Target-guided video analysis is queued."
            target_config = {"target_search": {"object_type": selected_type, "reference_path": str(reference_path)}}
            connection.execute(
                """INSERT INTO analysis_jobs
                   (id, video_id, status, created_at, progress, message, summary_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (job_id, video_id, "queued", created_at, 0.0, message, json.dumps(target_config)),
            )
        if not await enqueue_analysis_job(job_id):
            with get_connection() as connection:
                connection.execute(
                    """UPDATE analysis_jobs SET status = 'failed',
                       message = 'The analysis queue is unavailable. Please retry.',
                       error = 'Could not enqueue the target-guided analysis job.', completed_at = ?
                       WHERE id = ?""",
                    (_utc_now().isoformat(), job_id),
                )
            reference_path.unlink(missing_ok=True)
            raise HTTPException(status_code=503, detail="The analysis queue is full. Please retry shortly.")
    except Exception:
        if reference_path.exists():
            reference_path.unlink(missing_ok=True)
        raise
    return _read_analysis_job(job_id)


@router.get("/jobs/latest", response_model=AnalysisJobRead)
async def get_latest_analysis_job() -> AnalysisJobRead:
    """Restore the most recently created analysis after a browser refresh."""
    with get_connection() as connection:
        row = connection.execute(
            "SELECT id FROM analysis_jobs ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="No analysis jobs are available")
    return _read_analysis_job(str(row["id"]))


@router.get("/jobs/{job_id}/behavior-analysis")
async def get_behavior_analysis(job_id: str) -> dict:
    """Derive explainable movement and scene-activity observations from saved tracks."""
    with get_connection() as connection:
        job = connection.execute(
            """SELECT id, status, processed_frames, duration_seconds, summary_json
               FROM analysis_jobs WHERE id = ?""",
            (job_id,),
        ).fetchone()
        if job is None:
            raise HTTPException(status_code=404, detail="Analysis job not found")
        if job["status"] not in {"completed", "partial"}:
            raise HTTPException(status_code=409, detail="Behavior analysis is available after object detection finishes")
        rows = connection.execute(
            """SELECT frame_number, timestamp_seconds, tracking_id, class_name,
                      confidence, x1, y1, x2, y2
               FROM object_detections
               WHERE job_id = ? AND tracking_id IS NOT NULL
               ORDER BY frame_number ASC, tracking_id ASC""",
            (job_id,),
        ).fetchall()

    if not rows:
        return {
            "job_id": job_id,
            "status": job["status"],
            "summary": {
                "people_observed": 0,
                "vehicles_observed": 0,
                "other_objects_observed": 0,
                "maximum_people_visible": 0,
                "events_detected": 0,
            },
            "events": [],
            "activity_timeline": [],
            "tracks": [],
            "method": "Object-presence and tracked-movement analysis",
            "limitations": [
                "No tracked observations were available for behavior analysis.",
                "This report does not infer intent, emotion, identity, or unobserved actions.",
            ],
        }

    tracks: dict[int, dict] = {}
    frames: dict[int, dict] = {}
    for row in rows:
        tracking_id = int(row["tracking_id"])
        class_name = str(row["class_name"]).casefold()
        timestamp = float(row["timestamp_seconds"])
        x1, y1, x2, y2 = (float(row[key]) for key in ("x1", "y1", "x2", "y2"))
        center_x = (x1 + x2) / 2.0
        center_y = (y1 + y2) / 2.0
        track = tracks.setdefault(
            tracking_id,
            {"tracking_id": tracking_id, "class_name": class_name, "points": [], "confidence_sum": 0.0},
        )
        track["points"].append({
            "time": timestamp,
            "x": center_x,
            "y": center_y,
            "confidence": float(row["confidence"]),
        })
        track["confidence_sum"] += float(row["confidence"])

        frame = frames.setdefault(
            int(row["frame_number"]),
            {"time": timestamp, "people": set(), "vehicles": set(), "objects": set()},
        )
        frame["objects"].add(tracking_id)
        if class_name == "person":
            frame["people"].add(tracking_id)
        elif class_name in {"car", "bus", "truck", "motorcycle", "bicycle"}:
            frame["vehicles"].add(tracking_id)

    events: list[dict] = []
    track_summaries: list[dict] = []
    movement_count = 0
    prolonged_count = 0

    for tracking_id, track in tracks.items():
        points = sorted(track["points"], key=lambda item: item["time"])
        first, last = points[0], points[-1]
        duration = max(0.0, last["time"] - first["time"])
        path_distance = sum(
            ((right["x"] - left["x"]) ** 2 + (right["y"] - left["y"]) ** 2) ** 0.5
            for left, right in zip(points, points[1:])
        )
        mean_x = sum(item["x"] for item in points) / len(points)
        mean_y = sum(item["y"] for item in points) / len(points)
        spread = max(
            (((item["x"] - mean_x) ** 2 + (item["y"] - mean_y) ** 2) ** 0.5)
            for item in points
        )
        dx, dy = last["x"] - first["x"], last["y"] - first["y"]
        if abs(dx) >= abs(dy):
            direction = "right" if dx > 0 else "left" if dx < 0 else "little net horizontal change"
        else:
            direction = "down" if dy > 0 else "up"

        track_summaries.append({
            "tracking_id": tracking_id,
            "class_name": track["class_name"],
            "first_seen_seconds": round(first["time"], 2),
            "last_seen_seconds": round(last["time"], 2),
            "visible_duration_seconds": round(duration, 2),
            "observations": len(points),
            "average_detection_confidence": round(track["confidence_sum"] / len(points), 3),
            "path_distance_frame_widths": round(path_distance, 3),
            "movement_direction": direction,
        })

        if duration >= 0.75 and path_distance >= 0.045:
            movement_count += 1
            events.append({
                "id": f"movement-{tracking_id}",
                "category": "movement",
                "title": f"{track['class_name'].capitalize()} moved through the camera view",
                "description": f"Track #{tracking_id} showed visible movement, with a net direction toward {direction}.",
                "time_seconds": round(first["time"], 2),
                "end_seconds": round(last["time"], 2),
                "tracking_id": tracking_id,
                "class_name": track["class_name"],
                "observation_count": len(points),
            })

        if track["class_name"] == "person" and duration >= 8.0 and spread <= 0.025:
            prolonged_count += 1
            events.append({
                "id": f"presence-{tracking_id}",
                "category": "extended_presence",
                "title": "Person remained in a similar area",
                "description": f"Person track #{tracking_id} stayed within a small area of the frame for about {round(duration)} seconds. This is a presence observation, not an assessment of intent.",
                "time_seconds": round(first["time"], 2),
                "end_seconds": round(last["time"], 2),
                "tracking_id": tracking_id,
                "class_name": "person",
                "observation_count": len(points),
            })

        if track["class_name"] == "person":
            if min(first["x"], first["y"], 1.0 - first["x"], 1.0 - first["y"]) <= 0.055:
                events.append({
                    "id": f"possible-entry-{tracking_id}",
                    "category": "possible_entry",
                    "title": "Person first appeared near the frame boundary",
                    "description": f"Person track #{tracking_id} began near the edge of the camera view; this may indicate entry into the visible area.",
                    "time_seconds": round(first["time"], 2),
                    "end_seconds": round(first["time"], 2),
                    "tracking_id": tracking_id,
                    "class_name": "person",
                    "observation_count": 1,
                })
            if min(last["x"], last["y"], 1.0 - last["x"], 1.0 - last["y"]) <= 0.055:
                events.append({
                    "id": f"possible-exit-{tracking_id}",
                    "category": "possible_exit",
                    "title": "Person last appeared near the frame boundary",
                    "description": f"Person track #{tracking_id} ended near the edge of the camera view; this may indicate leaving the visible area.",
                    "time_seconds": round(last["time"], 2),
                    "end_seconds": round(last["time"], 2),
                    "tracking_id": tracking_id,
                    "class_name": "person",
                    "observation_count": 1,
                })

    ordered_frames = sorted(frames.values(), key=lambda item: item["time"])
    maximum_people = max((len(frame["people"]) for frame in ordered_frames), default=0)
    crowd_threshold = 4
    crowd_group: list[dict] = []

    def add_crowd_event(group: list[dict]) -> None:
        if not group:
            return
        start_time, end_time = group[0]["time"], group[-1]["time"]
        peak = max(len(frame["people"]) for frame in group)
        if peak >= crowd_threshold and end_time - start_time >= 1.0:
            events.append({
                "id": f"group-presence-{round(start_time * 1000)}",
                "category": "group_presence",
                "title": "Several people were visible together",
                "description": f"At least {crowd_threshold} people were visible in the same sampled frames; the highest observed count was {peak}. This describes co-presence, not a conclusion about crowd behaviour.",
                "time_seconds": round(start_time, 2),
                "end_seconds": round(end_time, 2),
                "tracking_id": None,
                "class_name": "person",
                "observation_count": len(group),
            })

    for frame in ordered_frames:
        if len(frame["people"]) >= crowd_threshold:
            if crowd_group and frame["time"] - crowd_group[-1]["time"] > 1.0:
                add_crowd_event(crowd_group)
                crowd_group = []
            crowd_group.append(frame)
        else:
            add_crowd_event(crowd_group)
            crowd_group = []
    add_crowd_event(crowd_group)

    timeline_bins: dict[int, dict] = {}
    for frame in ordered_frames:
        second = int(frame["time"])
        bucket = timeline_bins.setdefault(
            second,
            {"time_seconds": second, "people_visible": 0, "vehicles_visible": 0, "objects_visible": 0},
        )
        bucket["people_visible"] = max(bucket["people_visible"], len(frame["people"]))
        bucket["vehicles_visible"] = max(bucket["vehicles_visible"], len(frame["vehicles"]))
        bucket["objects_visible"] = max(bucket["objects_visible"], len(frame["objects"]))

    events.sort(key=lambda item: (item["time_seconds"], item["category"], item["id"]))
    people_ids = {key for key, value in tracks.items() if value["class_name"] == "person"}
    vehicle_ids = {
        key for key, value in tracks.items()
        if value["class_name"] in {"car", "bus", "truck", "motorcycle", "bicycle"}
    }
    other_ids = set(tracks) - people_ids - vehicle_ids

    return {
        "job_id": job_id,
        "status": job["status"],
        "summary": {
            "people_observed": len(people_ids),
            "vehicles_observed": len(vehicle_ids),
            "other_objects_observed": len(other_ids),
            "maximum_people_visible": maximum_people,
            "movement_tracks": movement_count,
            "extended_presence_tracks": prolonged_count,
            "events_detected": len(events),
            "analysed_frames": int(job["processed_frames"] or 0),
            "duration_seconds": float(job["duration_seconds"] or 0.0),
        },
        "events": events[:100],
        "activity_timeline": list(timeline_bins.values()),
        "tracks": sorted(track_summaries, key=lambda item: (item["class_name"], item["first_seen_seconds"])),
        "method": "Tracked object presence, movement paths, frame-boundary appearances and co-presence patterns",
        "limitations": [
            "The current models measure visible objects and their movement. They do not yet recognise actions such as fighting, falling, running, theft, or intent.",
            "Possible entry and exit observations are inferred from the first or last detection near a frame edge; camera placement and missed detections can affect them.",
            "All reported events are observations for human review, not proof of identity or wrongdoing.",
        ],
    }


@router.get("/jobs/{job_id}", response_model=AnalysisJobRead)
async def get_analysis_job(job_id: str) -> AnalysisJobRead:
    """Read progress and object detections for an analysis job."""
    return _read_analysis_job(job_id)


@router.get("/jobs/{job_id}/preview")
async def get_analysis_preview(job_id: str) -> FileResponse:
    """Return the first annotated frame containing detected objects."""
    with get_connection() as connection:
        row = connection.execute(
            "SELECT preview_path FROM analysis_jobs WHERE id = ?", (job_id,)
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Analysis job not found")
    if not row["preview_path"]:
        raise HTTPException(status_code=404, detail="No annotated preview is available for this job")

    preview_path = Path(row["preview_path"])
    allowed_root = (DATA_DIR / "analysis").resolve()
    resolved_preview = preview_path.resolve()
    if allowed_root not in resolved_preview.parents or not resolved_preview.is_file():
        raise HTTPException(status_code=404, detail="Annotated preview file is missing")
    return FileResponse(
        resolved_preview,
        media_type="image/jpeg",
        filename=f"vision-{job_id}-preview.jpg",
    )


@router.get("/jobs/{job_id}/objects/{tracking_id}/thumbnail")
async def get_object_identity_thumbnail(job_id: str, tracking_id: int) -> FileResponse:
    """Return the clearest detector-backed crop for one confirmed object track."""
    with get_connection() as connection:
        row = connection.execute(
            "SELECT summary_json FROM analysis_jobs WHERE id = ?", (job_id,)
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Analysis job not found")

    summary_data = json.loads(row["summary_json"]) if row["summary_json"] else {}
    profiles = _target_match_profiles(summary_data)
    if not any(int(profile.get("tracking_id", -1)) == tracking_id for profile in profiles):
        raise HTTPException(status_code=404, detail="Object identity thumbnail not found")

    thumbnail_path = DATA_DIR / "analysis" / job_id / "objects" / f"{tracking_id}.jpg"
    allowed_root = (DATA_DIR / "analysis").resolve()
    resolved_thumbnail = thumbnail_path.resolve()
    if allowed_root not in resolved_thumbnail.parents or not resolved_thumbnail.is_file():
        raise HTTPException(status_code=404, detail="Object identity thumbnail is unavailable")
    return FileResponse(resolved_thumbnail, media_type="image/jpeg", filename=f"vision-{job_id}-object-{tracking_id}.jpg")


def _get_annotated_video_storage_path(job_id: str) -> str:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT annotated_video_path FROM analysis_jobs WHERE id = ?", (job_id,)
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Analysis job not found")
    if not row["annotated_video_path"]:
        raise HTTPException(status_code=404, detail="The annotated video is not ready for this analysis")
    with get_connection() as connection:
        summary_row = connection.execute(
            "SELECT summary_json FROM analysis_jobs WHERE id = ?", (job_id,)
        ).fetchone()
    saved_summary = json.loads(summary_row["summary_json"]) if summary_row and summary_row["summary_json"] else {}
    if isinstance(saved_summary, dict) and isinstance(saved_summary.get("target_search"), dict):
        raise HTTPException(
            status_code=409,
            detail="Appearance Search uses individual annotated match clips, not a full-length annotated video.",
        )
    return str(row["annotated_video_path"])


async def _annotated_video_response(job_id: str, *, download: bool = False) -> FileResponse:
    storage_path = _get_annotated_video_storage_path(job_id)
    filename = f"vision-{job_id}-annotated.mp4" if download else None

    if storage_path.startswith("appwrite://"):
        file_id = storage_path.removeprefix("appwrite://")
        try:
            file_bytes = await asyncio.to_thread(download_appwrite_video, file_id)
        except Exception as error:
            logger.exception("Could not retrieve annotated video %s from Appwrite", file_id)
            raise HTTPException(status_code=502, detail="The annotated video could not be retrieved from cloud storage.") from error

        with tempfile.NamedTemporaryFile(prefix="vision-annotated-response-", suffix=".mp4", delete=False) as handle:
            temporary_path = Path(handle.name)
            handle.write(file_bytes)
        return FileResponse(
            temporary_path,
            media_type="video/mp4",
            filename=filename,
            background=BackgroundTask(temporary_path.unlink, missing_ok=True),
        )

    video_path = Path(storage_path)
    allowed_root = (DATA_DIR / "analysis").resolve()
    resolved_video = video_path.resolve()
    if allowed_root not in resolved_video.parents or not resolved_video.is_file():
        raise HTTPException(status_code=404, detail="Annotated video file is missing")
    return FileResponse(
        resolved_video,
        media_type="video/mp4",
        filename=filename,
    )


def _render_saved_annotated_video(job_id: str) -> AnalysisJobRead:
    """Render an annotated MP4 from persisted detections without rerunning detection."""
    with get_connection() as connection:
        job = connection.execute(
            """SELECT jobs.id, jobs.video_id, jobs.status, jobs.summary_json,
                      jobs.message, jobs.annotated_video_path, videos.storage_path
               FROM analysis_jobs AS jobs
               JOIN videos ON videos.id = jobs.video_id
               WHERE jobs.id = ?""",
            (job_id,),
        ).fetchone()
        if job is None:
            raise HTTPException(status_code=404, detail="Analysis job not found")
        saved_summary = json.loads(job["summary_json"]) if job["summary_json"] else {}
        if isinstance(saved_summary, dict) and isinstance(saved_summary.get("target_search"), dict):
            raise HTTPException(
                status_code=409,
                detail="Appearance Search uses individual annotated match clips, not a full-length annotated video.",
            )
        if job["status"] not in {"completed", "partial"}:
            raise HTTPException(status_code=409, detail="Wait for object detection to finish before rendering the annotated video")
        if job["annotated_video_path"]:
            current_path = str(job["annotated_video_path"])
            if current_path.startswith("appwrite://"):
                return _read_analysis_job(job_id)
            if Path(current_path).is_file():
                return _read_analysis_job(job_id)

        rows = connection.execute(
            """SELECT frame_number, tracking_id, class_id, class_name, confidence,
                      x1, y1, x2, y2, frame_width, frame_height
               FROM object_detections
               WHERE job_id = ? AND tracking_id IS NOT NULL
               ORDER BY tracking_id ASC, frame_number ASC""",
            (job_id,),
        ).fetchall()

    if not rows:
        raise HTTPException(status_code=422, detail="No tracked object observations are available to annotate")

    track_history: dict[int, list[dict]] = {}
    for row in rows:
        tracking_id = int(row["tracking_id"])
        frame_width = max(1, int(row["frame_width"]))
        frame_height = max(1, int(row["frame_height"]))
        track_history.setdefault(tracking_id, []).append({
            "frame_number": int(row["frame_number"]),
            "class_id": int(row["class_id"]),
            "class_name": str(row["class_name"]),
            "confidence": float(row["confidence"]),
            "x1": float(row["x1"]) * frame_width,
            "y1": float(row["y1"]) * frame_height,
            "x2": float(row["x2"]) * frame_width,
            "y2": float(row["y2"]) * frame_height,
            "predicted": False,
        })

    renderable_tracks = filter_renderable_tracks(
        track_history,
        confidence_threshold=ANNOTATION_CONFIDENCE_THRESHOLD,
        minimum_observations=MIN_TRACK_OBSERVATIONS,
    )
    if not renderable_tracks:
        raise HTTPException(status_code=422, detail="The saved detections do not contain enough confirmed tracks to annotate")

    use_appwrite_storage = appwrite_is_configured()
    if use_appwrite_storage:
        render_root = Path(tempfile.gettempdir()) / "vision-annotated"
    else:
        render_root = DATA_DIR / "analysis" / job_id
    render_root.mkdir(parents=True, exist_ok=True)

    with materialize_video(str(job["storage_path"])) as source_path:
        minimum_free_bytes = int(source_path.stat().st_size * 1.25) + 8 * 1024 * 1024
        free_bytes = shutil.disk_usage(render_root).free
        if free_bytes < minimum_free_bytes:
            raise HTTPException(
                status_code=507,
                detail=(
                    "There is not enough free space in the temporary rendering workspace. "
                    f"Available: {free_bytes // (1024 * 1024)} MB; "
                    f"estimated required: {minimum_free_bytes // (1024 * 1024)} MB."
                ),
            )

        output_path = render_root / f"vision-{job_id}-annotated.mp4"
        try:
            rendered_path, rendered_frames, note = render_annotated_video(
                source_path,
                output_path,
                renderable_tracks,
                confidence_threshold=ANNOTATION_CONFIDENCE_THRESHOLD,
                minimum_observations=MIN_TRACK_OBSERVATIONS,
                max_interpolation_gap_seconds=MAX_INTERPOLATION_GAP_SECONDS,
            )

            if use_appwrite_storage:
                file_id = upload_media_asset(
                    rendered_path,
                    video_id=str(job["video_id"]),
                    filename=f"vision-{job_id}-annotated.mp4",
                    content_type="video/mp4",
                    asset_type="annotated_video",
                    created_at=_utc_now().isoformat(),
                )
                annotated_storage_path = f"appwrite://{file_id}"
                rendered_path.unlink(missing_ok=True)
            else:
                annotated_storage_path = str(rendered_path)
        except Exception:
            output_path.unlink(missing_ok=True)
            logger.exception("Could not regenerate annotated video for completed job %s", job_id)
            raise

    summary = json.loads(job["summary_json"]) if job["summary_json"] else {}
    summary["annotated_video_frames"] = rendered_frames
    summary["annotated_tracks"] = len(renderable_tracks)
    summary["annotated_video_warning"] = None
    summary["annotated_video_note"] = note
    old_message = str(job["message"] or "Object detection completed.")
    warning_start = old_message.find(" Annotated video was not generated:")
    if warning_start >= 0:
        old_message = old_message[:warning_start]
    final_message = old_message.rstrip() + " The full annotated MP4 is ready for playback."

    with get_connection() as connection:
        connection.execute(
            """UPDATE analysis_jobs
               SET annotated_video_path = ?, summary_json = ?, message = ?
               WHERE id = ?""",
            (annotated_storage_path, json.dumps(summary), final_message, job_id),
        )
    return _read_analysis_job(job_id)


@router.post("/jobs/{job_id}/annotated-video/render", response_model=AnalysisJobRead)
async def render_saved_annotated_video(job_id: str) -> AnalysisJobRead:
    """Create the annotated MP4 from saved detections without re-running object detection."""
    return await asyncio.to_thread(_render_saved_annotated_video, job_id)

@router.get("/jobs/{job_id}/matches/{tracking_id}/clip")
async def get_target_match_clip(job_id: str, tracking_id: int) -> FileResponse:
    """Stream the short annotated clip for one of the five ranked target matches."""
    storage_path = _target_match_clip_storage_path(job_id, tracking_id)
    filename = f"vision-{job_id}-match-{tracking_id}.mp4"
    if storage_path.startswith("appwrite://"):
        file_id = storage_path.removeprefix("appwrite://")
        try:
            file_bytes = await asyncio.to_thread(download_appwrite_video, file_id)
        except Exception as error:
            logger.exception("Could not retrieve target-match clip %s from Appwrite", file_id)
            raise HTTPException(
                status_code=502,
                detail="The target-match clip could not be retrieved from cloud storage.",
            ) from error
        with tempfile.NamedTemporaryFile(
            prefix="vision-match-response-", suffix=".mp4", delete=False
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(file_bytes)
        return FileResponse(
            temporary_path,
            media_type="video/mp4",
            filename=filename,
            background=BackgroundTask(temporary_path.unlink, missing_ok=True),
        )

    clip_path = Path(storage_path)
    allowed_root = (DATA_DIR / "analysis" / job_id / "matches").resolve()
    resolved_clip = clip_path.resolve()
    if allowed_root not in resolved_clip.parents or not resolved_clip.is_file():
        raise HTTPException(status_code=404, detail="The annotated match clip file is missing")
    return FileResponse(resolved_clip, media_type="video/mp4", filename=filename)




@router.get("/jobs/{job_id}/annotated-video")
async def get_annotated_video(job_id: str) -> FileResponse:
    """Stream the complete annotated MP4 for inline browser playback."""
    return await _annotated_video_response(job_id)


@router.get("/jobs/{job_id}/annotated-video/download")
async def download_annotated_video(job_id: str) -> FileResponse:
    """Download the complete annotated MP4."""
    return await _annotated_video_response(job_id, download=True)

MAX_OBJECT_REFERENCE_IMAGE_BYTES = 15 * 1024 * 1024
OBJECT_SEARCH_MAX_ROWS = 12000
OBJECT_SEARCH_MAX_SAMPLES = 600


def _search_object_in_analysis(job_id: str, image_bytes: bytes, object_type: str) -> dict:
    """Rank confirmed video-local object profiles against a reference image using OSNet."""
    selected_type = object_type.strip().casefold()
    if selected_type not in {"person", "vehicle"}:
        raise HTTPException(status_code=422, detail="Choose either Person or Vehicle.")

    with get_connection() as connection:
        job = connection.execute(
            """SELECT jobs.status, jobs.summary_json, videos.storage_path
               FROM analysis_jobs AS jobs
               JOIN videos ON videos.id = jobs.video_id
               WHERE jobs.id = ?""",
            (job_id,),
        ).fetchone()
        if job is None:
            raise HTTPException(status_code=404, detail="Analysis job not found.")
        if job["status"] not in {"completed", "partial"}:
            raise HTTPException(status_code=409, detail="Run object detection on this video before searching for an object.")
        summary = json.loads(job["summary_json"]) if job["summary_json"] else {}
        profiles = summary.get("object_profiles", [])
        profile_by_id = {
            int(profile.get("tracking_id", -1)): profile
            for profile in profiles
            if isinstance(profile, dict) and profile.get("tracking_id") is not None
        }
        if not profile_by_id:
            return {
                "job_id": job_id,
                "object_type": selected_type,
                "model": "Open Model Zoo OSNet appearance re-identification",
                "candidate_count": 0,
                "results": [],
                "human_review_required": True,
                "message": "No confirmed object profiles are available in this video.",
            }

        class_names = ("person",) if selected_type == "person" else ("car", "bus", "truck")
        placeholders = ",".join("?" for _ in class_names)
        rows = connection.execute(
            f"""SELECT frame_number, timestamp_seconds, tracking_id, class_name,
                       confidence, x1, y1, x2, y2, frame_width, frame_height
                FROM object_detections
                WHERE job_id = ?
                  AND tracking_id IS NOT NULL
                  AND confidence >= 0.20
                  AND class_name IN ({placeholders})
                ORDER BY tracking_id ASC, frame_number ASC, confidence DESC
                LIMIT ?""",
            (job_id, *class_names, OBJECT_SEARCH_MAX_ROWS),
        ).fetchall()
        stored_path = str(job["storage_path"])
        video_path = Path(stored_path)
        temporary_source = None
        if stored_path.startswith("appwrite://"):
            import tempfile
            suffix = Path(str(job_id) + ".mp4").suffix
            handle = tempfile.NamedTemporaryFile(prefix="vision-search-", suffix=suffix, delete=False)
            temporary_source = Path(handle.name)
            handle.close()
            temporary_source.write_bytes(download_appwrite_video(stored_path.removeprefix("appwrite://")))
            video_path = temporary_source

    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="The source video is no longer available.")

    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    reference_frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if reference_frame is None or reference_frame.size == 0:
        raise HTTPException(status_code=415, detail="The reference file is not a supported image. Use JPG, PNG or WEBP.")
    image_height, image_width = reference_frame.shape[:2]
    if min(image_height, image_width) < 20:
        raise HTTPException(status_code=422, detail="The reference image is too small. Upload a clearer image or crop.")
    if max(image_height, image_width) > 8192:
        raise HTTPException(status_code=413, detail="The reference image dimensions are too large.")

    reference_class = "person" if selected_type == "person" else "car"
    extractor = ReIdFeatureExtractor()
    reference_features = extractor.extract(
        reference_frame,
        (0, 0, image_width, image_height),
        reference_class,
    )
    reference_embedding = reference_features.get("embedding")
    if not reference_embedding:
        raise HTTPException(
            status_code=422,
            detail="Vision could not create a reliable appearance embedding from that image. Try a clear, tightly cropped image of the person or vehicle.",
        )
    reference_vector = np.asarray(reference_embedding, dtype=np.float32)

    # Keep a small, evenly spaced set of detector-backed crops per profile. This
    # bounds CPU work while still checking multiple appearances across the clip.
    grouped_rows: dict[int, list] = {}
    seen_frames: dict[int, set[int]] = {}
    for row in rows:
        tracking_id = int(row["tracking_id"])
        if tracking_id not in profile_by_id:
            continue
        frame_number = int(row["frame_number"])
        if frame_number in seen_frames.setdefault(tracking_id, set()):
            continue
        seen_frames[tracking_id].add(frame_number)
        grouped_rows.setdefault(tracking_id, []).append(row)

    track_ids = sorted(grouped_rows)
    if not track_ids:
        return {
            "job_id": job_id,
            "object_type": selected_type,
            "model": "Open Model Zoo OSNet appearance re-identification",
            "candidate_count": 0,
            "results": [],
            "human_review_required": True,
            "message": "No confirmed profiles of that object type were found in this video.",
        }

    # Bound inference cost and spread samples across the full duration of each
    # candidate track. If there are more tracks than the budget, choose tracks
    # evenly across the ordered candidate set rather than exceeding the cap.
    if len(track_ids) > OBJECT_SEARCH_MAX_SAMPLES:
        track_indices = np.linspace(
            0, len(track_ids) - 1, OBJECT_SEARCH_MAX_SAMPLES, dtype=int
        )
        selected_track_ids = [track_ids[int(index)] for index in sorted(set(track_indices.tolist()))]
    else:
        selected_track_ids = track_ids

    samples_per_track = max(
        1, min(12, OBJECT_SEARCH_MAX_SAMPLES // max(1, len(selected_track_ids)))
    )
    samples = []
    for tracking_id in selected_track_ids:
        track_rows = grouped_rows[tracking_id]
        if len(track_rows) <= samples_per_track:
            selected_rows = track_rows
        else:
            indices = np.linspace(0, len(track_rows) - 1, samples_per_track, dtype=int)
            selected_rows = [track_rows[int(index)] for index in sorted(set(indices.tolist()))]
        samples.extend(selected_rows)
    samples.sort(key=lambda item: (int(item["frame_number"]), int(item["tracking_id"])))

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise HTTPException(status_code=422, detail="Vision could not reopen the uploaded video for appearance search.")

    candidate_scores: dict[int, dict] = {}
    current_frame_number = -1
    current_frame = None
    try:
        for detection in samples:
            frame_number = int(detection["frame_number"])
            if frame_number != current_frame_number:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
                ok, current_frame = capture.read()
                current_frame_number = frame_number
                if not ok or current_frame is None:
                    continue

            frame_height, frame_width = current_frame.shape[:2]
            box = (
                max(0, min(frame_width, int(round(float(detection["x1"]) * frame_width)))),
                max(0, min(frame_height, int(round(float(detection["y1"]) * frame_height)))),
                max(0, min(frame_width, int(round(float(detection["x2"]) * frame_width)))),
                max(0, min(frame_height, int(round(float(detection["y2"]) * frame_height)))),
            )
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            features = extractor.extract(current_frame, box, str(detection["class_name"]))
            embedding = features.get("embedding")
            if not embedding:
                continue
            score = float(np.dot(reference_vector, np.asarray(embedding, dtype=np.float32)))
            if not np.isfinite(score):
                continue

            tracking_id = int(detection["tracking_id"])
            candidate = candidate_scores.setdefault(
                tracking_id,
                {
                    "scores": [],
                    "similarity_score": -1.0,
                    "best_timestamp_seconds": 0.0,
                    "best_frame_number": 0,
                    "sample_count": 0,
                },
            )
            candidate["scores"].append(score)
            candidate["sample_count"] += 1
            if score > candidate["similarity_score"]:
                candidate["similarity_score"] = score
                candidate["best_timestamp_seconds"] = round(float(detection["timestamp_seconds"]), 3)
                candidate["best_frame_number"] = frame_number
    finally:
        capture.release()
        if temporary_source is not None:
            temporary_source.unlink(missing_ok=True)

    results = []
    for tracking_id, candidate in candidate_scores.items():
        profile = profile_by_id.get(tracking_id)
        if profile is None:
            continue
        # A single lucky frame should not dominate the ranking. Use the mean
        # of the strongest three observations (or all available observations
        # for short tracks), while retaining the best frame for the snapshot.
        strongest_scores = sorted(candidate["scores"], reverse=True)[:3]
        consistent_score = float(np.mean(strongest_scores)) if strongest_scores else -1.0
        results.append({
            "tracking_id": tracking_id,
            "object_id": profile.get("object_id") or f"OBJ-{tracking_id:04d}",
            "class_name": profile.get("class_name", "object"),
            "class_tracking_id": profile.get("class_tracking_id"),
            "identity_status": profile.get("identity_status", "provisional"),
            "similarity_score": round(consistent_score, 4),
            "best_frame_score": round(float(candidate["similarity_score"]), 4),
            "best_timestamp_seconds": candidate["best_timestamp_seconds"],
            "best_frame_number": candidate["best_frame_number"],
            "sample_count": candidate["sample_count"],
            "thumbnail_url": profile.get("thumbnail_url"),
        })
    results.sort(key=lambda item: item["similarity_score"], reverse=True)
    return {
        "job_id": job_id,
        "object_type": selected_type,
        "model": "Open Model Zoo OSNet appearance re-identification",
        "candidate_count": len(results),
        "results": results[:20],
        "human_review_required": True,
        "message": "Candidates are ranked using similarity across multiple sampled appearances. Scores are not calibrated probabilities or proof of identity.",
        "samples_checked": len(samples),
    }


@router.post("/jobs/{job_id}/object-search")
async def search_object_in_video(
    job_id: str,
    target_image: UploadFile = File(...),
    object_type: str = Form("person"),
) -> dict:
    """Find likely appearances of a reference person or road vehicle in an analysed video."""
    if target_image.content_type and not target_image.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Upload a reference image, not a video or document.")
    image_bytes = await target_image.read(MAX_OBJECT_REFERENCE_IMAGE_BYTES + 1)
    await target_image.close()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="The reference image is empty.")
    if len(image_bytes) > MAX_OBJECT_REFERENCE_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="The reference image must be 15 MB or smaller.")
    return await asyncio.to_thread(_search_object_in_analysis, job_id, image_bytes, object_type)
