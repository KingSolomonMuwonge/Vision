"""Recorded-video upload and analysis-job endpoints.

Uploads are stored on the API host's configured data directory. This is an
initial single-instance setup; use object storage and authentication before
opening the API to untrusted public traffic.
"""
from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from app.schemas.video import AnalysisJobRead, VideoRead
from app.services.database import get_connection

router = APIRouter(prefix="/videos", tags=["videos"])
UPLOAD_DIR = Path(os.getenv("VISION_UPLOAD_DIR", "data/uploads"))
MAX_UPLOAD_BYTES = int(os.getenv("VISION_MAX_UPLOAD_BYTES", str(500 * 1024 * 1024)))
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".webm"}
CHUNK_SIZE = 1024 * 1024


@router.post("", response_model=VideoRead, status_code=status.HTTP_201_CREATED)
async def upload_video(file: UploadFile = File(...)) -> VideoRead:
    """Save an authorized video clip and persist its metadata."""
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


@router.post("/{video_id}/analysis", response_model=AnalysisJobRead, status_code=status.HTTP_202_ACCEPTED)
async def request_analysis(video_id: str) -> AnalysisJobRead:
    """Create a visible placeholder job until the inference worker is installed."""
    with get_connection() as connection:
        video = connection.execute("SELECT id FROM videos WHERE id = ?", (video_id,)).fetchone()
        if video is None:
            raise HTTPException(status_code=404, detail="Video not found")
        job_id = str(uuid4())
        created_at = datetime.now(UTC).isoformat()
        connection.execute(
            "INSERT INTO analysis_jobs (id, video_id, status, created_at) VALUES (?, ?, ?, ?)",
            (job_id, video_id, "awaiting_engine", created_at),
        )
    return AnalysisJobRead(
        id=job_id,
        video_id=video_id,
        status="awaiting_engine",
        created_at=datetime.fromisoformat(created_at),
        message="Video received. The AI inference worker is not configured yet.",
    )


@router.get("/jobs/{job_id}", response_model=AnalysisJobRead)
async def get_analysis_job(job_id: str) -> AnalysisJobRead:
    """Read the status of an analysis job."""
    with get_connection() as connection:
        row = connection.execute(
            "SELECT id, video_id, status, created_at FROM analysis_jobs WHERE id = ?", (job_id,)
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Analysis job not found")
    return AnalysisJobRead(
        **dict(row),
        message="The AI inference worker is not configured yet.",
    )
