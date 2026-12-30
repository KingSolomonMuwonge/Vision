"""Vision API application entry point."""
import asyncio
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
from app.services.appwrite_storage import delete_media_asset
from app.services.database import (
    cleanup_expired_analysis_jobs,
    cleanup_legacy_local_videos,
    cleanup_stale_upload_sessions,
    init_db,
)


async def _analysis_housekeeping_loop() -> None:
    """Periodically remove expired job records and their derived media."""
    retention_days = max(1, int(os.getenv("VISION_ANALYSIS_RETENTION_DAYS", "30")))
    interval_seconds = max(1, int(os.getenv("VISION_CLEANUP_INTERVAL_HOURS", "24"))) * 3600
    logger = logging.getLogger(__name__)

    while True:
        try:
            result = await asyncio.to_thread(
                cleanup_expired_analysis_jobs,
                retention_days=retention_days,
                remote_asset_deleter=delete_media_asset,
            )
            if result["deleted"] or result["skipped"]:
                logger.info(
                    "Analysis housekeeping completed: %s",
                    json.dumps(result, sort_keys=True),
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Automatic analysis housekeeping failed; it will retry later.")
        await asyncio.sleep(interval_seconds)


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
    housekeeping_task = asyncio.create_task(
        _analysis_housekeeping_loop(), name="vision-analysis-housekeeping"
    )
    try:
        yield
    finally:
        housekeeping_task.cancel()
        try:
            await housekeeping_task
        except asyncio.CancelledError:
            pass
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
