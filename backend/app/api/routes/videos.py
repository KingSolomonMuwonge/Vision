"""Recorded-video upload, object-detection jobs and result endpoints."""
from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse

from app.schemas.video import (
    AnalysisJobRead,
    AnalysisSummary,
    ObjectDetectionRead,
    VideoRead,
)
from app.services.database import get_connection
from app.services.video_analysis import process_analysis_job

router = APIRouter(prefix="/videos", tags=["videos"])
UPLOAD_DIR = Path(os.getenv("VISION_UPLOAD_DIR", "data/uploads"))
MAX_UPLOAD_BYTES = int(os.getenv("VISION_MAX_UPLOAD_BYTES", str(500 * 1024 * 1024)))
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".webm"}
CHUNK_SIZE = 1024 * 1024
MAX_RETURNED_DETECTIONS = 500


@router.post("", response_model=VideoRead, status_code=status.HTTP_201_CREATED)
async def upload_video(file: UploadFile = File(...)) -> VideoRead:
    """Save an uploaded video clip and persist its metadata."""
    original_name = Path(file.filename or "video").name
    extension = Path(original_name).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Unsupported video format")

    video_id = str(uuid4())
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    destination = UPLOAD_DIR / f"{video_id}{extension}"
    total_bytes = 0

    try:
        with destination.open("wb") as output:
            while chunk := await file.read(CHUNK_SIZE):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Video exceeds the upload size limit")
                output.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="The uploaded video is empty")

        created_at = datetime.now(UTC).isoformat()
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


def _read_analysis_job(job_id: str) -> AnalysisJobRead:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT * FROM analysis_jobs WHERE id = ?", (job_id,)
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Analysis job not found")

        detection_rows = connection.execute(
            """SELECT frame_number, timestamp_seconds, class_id, class_name,
                      confidence, x1, y1, x2, y2
               FROM object_detections
               WHERE job_id = ?
               ORDER BY timestamp_seconds ASC, confidence DESC
               LIMIT ?""",
            (job_id, MAX_RETURNED_DETECTIONS),
        ).fetchall()

    summary_data = json.loads(row["summary_json"]) if row["summary_json"] else None
    summary = AnalysisSummary(**summary_data) if summary_data else None
    preview_path = Path(row["preview_path"]) if row["preview_path"] else None
    preview_url = f"/api/v1/videos/jobs/{job_id}/preview" if preview_path and preview_path.is_file() else None
    detections = [ObjectDetectionRead(**dict(item)) for item in detection_rows]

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
        detections_truncated=int(row["detection_count"] or 0) > len(detections),
        preview_url=preview_url,
        error=row["error"],
    )


@router.post(
    "/{video_id}/analysis",
    response_model=AnalysisJobRead,
    status_code=status.HTTP_202_ACCEPTED,
)
async def request_analysis(
    video_id: str,
    background_tasks: BackgroundTasks,
) -> AnalysisJobRead:
    """Queue asynchronous object detection for an uploaded video."""
    with get_connection() as connection:
        video = connection.execute("SELECT id FROM videos WHERE id = ?", (video_id,)).fetchone()
        if video is None:
            raise HTTPException(status_code=404, detail="Video not found")

        job_id = str(uuid4())
        created_at = datetime.now(UTC).isoformat()
        message = "Video received. Object detection is queued."
        connection.execute(
            """INSERT INTO analysis_jobs
               (id, video_id, status, created_at, progress, message)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (job_id, video_id, "queued", created_at, 0.0, message),
        )

    background_tasks.add_task(process_analysis_job, job_id)
    return AnalysisJobRead(
        id=job_id,
        video_id=video_id,
        status="queued",
        created_at=datetime.fromisoformat(created_at),
        message=message,
    )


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
    if not preview_path.is_file():
        raise HTTPException(status_code=404, detail="Annotated preview file is missing")
    return FileResponse(preview_path, media_type="image/jpeg", filename=f"vision-{job_id}-preview.jpg")
