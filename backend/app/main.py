"""Initial HTTP API for Vision.

This module intentionally contains only the health endpoint. Camera ingestion,
computer-vision inference, and alerting will be introduced as separate,
testable components in later milestones.
"""

from fastapi import FastAPI

app = FastAPI(
    title="Vision API",
    description="AI-assisted video intelligence platform",
    version="0.1.0",
)


@app.get("/health", tags=["system"])
async def health() -> dict[str, str]:
    """Report whether the API process is responding."""
    return {"status": "ok", "service": "vision-api"}
