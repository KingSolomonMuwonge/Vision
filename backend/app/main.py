"""Initial HTTP API for Vision."""

from fastapi import FastAPI

from app.api.routes.cameras import router as cameras_router

app = FastAPI(
    title="Vision API",
    description="AI-assisted video intelligence platform",
    version="0.2.0",
)
app.include_router(cameras_router, prefix="/api/v1")


@app.get("/health", tags=["system"])
async def health() -> dict[str, str]:
    """Report whether the API process is responding."""
    return {"status": "ok", "service": "vision-api"}
