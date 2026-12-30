"""Vision API application entry point."""
import json
import logging
import os
import shutil
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.cameras import router as cameras_router
from app.api.routes.videos import router as videos_router
from app.services.analysis_queue import start_analysis_worker, stop_analysis_worker
from app.services.database import cleanup_legacy_local_videos, cleanup_stale_upload_sessions, init_db


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    upload_temp_dir = Path(os.getenv("VISION_UPLOAD_TEMP_DIR", str(Path(os.getenv("VISION_DATA_DIR", "data")) / "upload_sessions")))
    expired_upload_ids = cleanup_stale_upload_sessions(
        max_age_hours=max(1, int(os.getenv("VISION_UPLOAD_SESSION_TTL_HOURS", "24")))
    )
    for upload_id in expired_upload_ids:
        shutil.rmtree(upload_temp_dir / upload_id, ignore_errors=True)
    if expired_upload_ids:
        logging.getLogger(__name__).info("Removed %d expired video upload sessions.", len(expired_upload_ids))

    # One-shot operational cleanup hook. It only accepts explicit video IDs
    # and the database service refuses Appwrite paths, active jobs, and paths
    # outside the configured upload folder. Remove the variable after use.
    prune_request = os.getenv("VISION_PRUNE_LOCAL_VIDEO_IDS", "").strip()
    if prune_request:
        try:
            requested_ids = json.loads(prune_request)
            if not isinstance(requested_ids, list) or not all(
                isinstance(video_id, str) for video_id in requested_ids
            ):
                raise ValueError("VISION_PRUNE_LOCAL_VIDEO_IDS must be a JSON array of video IDs.")
            result = cleanup_legacy_local_videos(requested_ids)
            logging.getLogger(__name__).info(
                "Legacy local video cleanup completed: %s",
                json.dumps(result, sort_keys=True),
            )
        except Exception:
            logging.getLogger(__name__).exception("Legacy local video cleanup was not completed.")

    await start_analysis_worker()
    try:
        yield
    finally:
        await stop_analysis_worker()


app = FastAPI(
    title="Vision API",
    description="AI-assisted video intelligence platform",
    version="0.5.0",
    lifespan=lifespan,
)

cors_origins = [
    origin.strip()
    for origin in os.getenv(
        "VISION_CORS_ORIGINS",
        "http://localhost:5173,https://vision-xcsf.netlify.app",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)
app.include_router(cameras_router, prefix="/api/v1")
app.include_router(videos_router, prefix="/api/v1")


@app.get("/", tags=["system"])
async def root() -> dict[str, str]:
    return {"service": "vision-api", "docs": "/docs"}


@app.get("/health", tags=["system"])
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "vision-api"}
