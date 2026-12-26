"""Video upload, resumable chunk upload and object-detection job endpoints."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import APIRouter, File, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import FileResponse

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
    MIN_TRACK_OBSERVATIONS,
    TRACK_VISIBLE_CONFIDENCE_THRESHOLD,
)
from app.services.database import DATA_DIR, cleanup_stale_upload_sessions, count_active_analysis_jobs, get_connection

router = APIRouter(prefix="/videos", tags=["videos"])
UPLOAD_DIR = Path(os.getenv("VISION_UPLOAD_DIR", "data/uploads"))
UPLOAD_TEMP_DIR = Path(os.getenv("VISION_UPLOAD_TEMP_DIR", str(DATA_DIR / "upload_sessions")))
MAX_UPLOAD_BYTES = int(os.getenv("VISION_MAX_UPLOAD_BYTES", str(500 * 1024 * 1024)))
CHUNK_SIZE = max(256 * 1024, int(os.getenv("VISION_UPLOAD_CHUNK_BYTES", str(2 * 1024 * 1024))))
UPLOAD_DISK_RESERVE_BYTES = max(32 * 1024 * 1024, int(os.getenv("VISION_UPLOAD_DISK_RESERVE_BYTES", str(128 * 1024 * 1024))))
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
    object_profiles_data = (summary_data or {}).get("object_profiles", [])
    object_profiles = [ObjectIdentityRead(**profile) for profile in object_profiles_data]
    summary = AnalysisSummary(**summary_data) if summary_data else None
    preview_path = Path(row["preview_path"]) if row["preview_path"] else None
    preview_url = (
        f"/api/v1/videos/jobs/{job_id}/preview"
        if preview_path and preview_path.is_file()
        else None
    )
    annotated_path = Path(row["annotated_video_path"]) if row["annotated_video_path"] else None
    annotated_video_url = (
        f"/api/v1/videos/jobs/{job_id}/annotated-video"
        if annotated_path and annotated_path.is_file()
        else None
    )
    annotated_video_download_url = (
        f"/api/v1/videos/jobs/{job_id}/annotated-video/download"
        if annotated_path and annotated_path.is_file()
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
    """Create a persistent upload session for Netlify-proxied chunked uploads."""
    filename, _ = _validate_filename(payload.filename)
    if payload.size_bytes > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Video exceeds the upload size limit")
    if payload.size_bytes <= 0:
        raise HTTPException(status_code=400, detail="The uploaded video is empty")

    expired_upload_ids = cleanup_stale_upload_sessions(
        max_age_hours=max(1, int(os.getenv("VISION_UPLOAD_SESSION_TTL_HOURS", "24")))
    )
    for expired_upload_id in expired_upload_ids:
        shutil.rmtree(UPLOAD_TEMP_DIR / expired_upload_id, ignore_errors=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    upload_id = str(uuid4())
    expected_chunks = (payload.size_bytes + CHUNK_SIZE - 1) // CHUNK_SIZE
    created_at = _utc_now().isoformat()
    upload_dir = UPLOAD_TEMP_DIR / upload_id
    upload_dir.mkdir(parents=True, exist_ok=False)

    try:
        # Reserve outstanding upload sizes under an immediate SQLite write
        # lock, so concurrent session creation cannot overcommit the volume.
        with get_connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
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
    """Stream one upload chunk to persistent storage; the operation is idempotent."""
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

    expected_size = min(
        int(session["chunk_size"]),
        int(session["size_bytes"]) - chunk_index * int(session["chunk_size"]),
    )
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
        with get_connection() as connection:
            connection.execute(
                """INSERT INTO videos
                   (id, filename, storage_path, content_type, size_bytes, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    video_id,
                    filename,
                    str(destination),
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

        created_at = _utc_now().isoformat()
        content_type = file.content_type or "application/octet-stream"
        with get_connection() as connection:
            connection.execute(
                """INSERT INTO videos
                   (id, filename, storage_path, content_type, size_bytes, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (video_id, original_name, str(destination), content_type, total_bytes, created_at),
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
    profiles = summary_data.get("object_profiles", [])
    if not any(int(profile.get("tracking_id", -1)) == tracking_id for profile in profiles):
        raise HTTPException(status_code=404, detail="Object identity thumbnail not found")

    thumbnail_path = DATA_DIR / "analysis" / job_id / "objects" / f"{tracking_id}.jpg"
    allowed_root = (DATA_DIR / "analysis").resolve()
    resolved_thumbnail = thumbnail_path.resolve()
    if allowed_root not in resolved_thumbnail.parents or not resolved_thumbnail.is_file():
        raise HTTPException(status_code=404, detail="Object identity thumbnail is unavailable")
    return FileResponse(resolved_thumbnail, media_type="image/jpeg", filename=f"vision-{job_id}-object-{tracking_id}.jpg")


def _get_annotated_video_path(job_id: str) -> Path:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT annotated_video_path FROM analysis_jobs WHERE id = ?", (job_id,)
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Analysis job not found")
    if not row["annotated_video_path"]:
        raise HTTPException(status_code=404, detail="The annotated video is not ready for this analysis")
    video_path = Path(row["annotated_video_path"])
    allowed_root = (DATA_DIR / "analysis").resolve()
    resolved_video = video_path.resolve()
    if allowed_root not in resolved_video.parents or not resolved_video.is_file():
        raise HTTPException(status_code=404, detail="Annotated video file is missing")
    return resolved_video


@router.get("/jobs/{job_id}/annotated-video")
async def get_annotated_video(job_id: str) -> FileResponse:
    """Stream the complete annotated MP4 for inline browser playback."""
    return FileResponse(
        _get_annotated_video_path(job_id),
        media_type="video/mp4",
    )


@router.get("/jobs/{job_id}/annotated-video/download")
async def download_annotated_video(job_id: str) -> FileResponse:
    """Download the complete annotated MP4."""
    return FileResponse(
        _get_annotated_video_path(job_id),
        media_type="video/mp4",
        filename=f"vision-{job_id}-annotated.mp4",
    )
