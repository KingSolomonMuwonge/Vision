"""Request and response schemas for camera resources."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator


class CameraCreate(BaseModel):
    """Data required to register a camera source.

    Store stream credentials in a secrets manager in a later deployment
    milestone; URLs containing embedded usernames or passwords are rejected.
    """

    name: str = Field(min_length=1, max_length=120)
    location: str | None = Field(default=None, max_length=200)
    stream_url: str = Field(min_length=1, max_length=2048)

    @field_validator("name")
    @classmethod
    def strip_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Camera name cannot be blank")
        return value

    @field_validator("stream_url")
    @classmethod
    def validate_stream_url(cls, value: str) -> str:
        value = value.strip()
        if not value.startswith(("rtsp://", "rtsps://", "http://", "https://")):
            raise ValueError("Stream URL must use RTSP, RTSPS, HTTP, or HTTPS")
        authority = value.split("//", 1)[1].split("/", 1)[0]
        if "@" in authority:
            raise ValueError("Do not embed credentials in stream URLs")
        return value


class CameraRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    location: str | None
    stream_protocol: Literal["rtsp", "rtsps", "http", "https"]
    status: Literal["not_connected", "online", "offline"]
    created_at: datetime
