"""Vision API application entry point."""
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.cameras import router as cameras_router
from app.api.routes.videos import router as videos_router
from app.services.analysis_queue import start_analysis_worker, stop_analysis_worker
from app.services.database import init_db


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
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
