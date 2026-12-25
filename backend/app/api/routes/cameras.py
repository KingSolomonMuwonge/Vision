"""Camera registration endpoints.

The initial registry is in-memory for local development only. It resets when
 the API process restarts and must be replaced with persistent storage before
production use.
"""

from datetime import UTC, datetime
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, status

from app.schemas.camera import CameraCreate, CameraRead

router = APIRouter(prefix="/cameras", tags=["cameras"])
_CAMERA_STORE: dict[UUID, CameraRead] = {}


def _protocol(stream_url: str) -> str:
    return stream_url.split(":", 1)[0].lower()


@router.post("", response_model=CameraRead, status_code=status.HTTP_201_CREATED)
async def register_camera(payload: CameraCreate) -> CameraRead:
    """Register a camera source without attempting to connect to it."""
    camera_id = uuid4()
    camera = CameraRead(
        id=camera_id,
        name=payload.name,
        location=payload.location,
        stream_protocol=_protocol(payload.stream_url),
        status="not_connected",
        created_at=datetime.now(UTC),
    )
    _CAMERA_STORE[camera_id] = camera
    return camera


@router.get("", response_model=list[CameraRead])
async def list_cameras() -> list[CameraRead]:
    """List cameras registered in this API process."""
    return list(_CAMERA_STORE.values())


@router.get("/{camera_id}", response_model=CameraRead)
async def get_camera(camera_id: UUID) -> CameraRead:
    """Return one registered camera."""
    camera = _CAMERA_STORE.get(camera_id)
    if camera is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Camera not found")
    return camera


@router.delete("/{camera_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_camera(camera_id: UUID) -> None:
    """Remove a camera from the in-memory development registry."""
    if _CAMERA_STORE.pop(camera_id, None) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Camera not found")
