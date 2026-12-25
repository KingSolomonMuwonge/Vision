"""Response schemas for video ingestion and analysis jobs."""
from datetime import datetime
from pydantic import BaseModel


class VideoRead(BaseModel):
    id: str
    filename: str
    content_type: str
    size_bytes: int
    created_at: datetime


class AnalysisJobRead(BaseModel):
    id: str
    video_id: str
    status: str
    created_at: datetime
    message: str
