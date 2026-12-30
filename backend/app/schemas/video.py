"""Response schemas for video uploads, object detection and analysis jobs."""
from datetime import datetime

from pydantic import BaseModel, Field


class VideoRead(BaseModel):
    id: str
    filename: str
    content_type: str
    size_bytes: int
    created_at: datetime


class VideoUploadInit(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    content_type: str = Field(default="application/octet-stream", max_length=128)
    size_bytes: int = Field(gt=0)


class VideoUploadSessionRead(BaseModel):
    upload_id: str
    chunk_size: int
    expected_chunks: int


class ObjectDetectionRead(BaseModel):
    frame_number: int
    timestamp_seconds: float
    tracking_id: int | None = None
    class_tracking_id: int | None = None
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class AnalysisSummary(BaseModel):
    frames_analyzed: int = 0
    total_detections: int = 0
    tracked_entities: int = 0
    tracking_model: str = "ByteTrack"
    annotated_video_frames: int = 0
    annotated_tracks: int = 0
    annotation_confidence_threshold: float = 0.35
    annotation_visible_confidence_threshold: float = 0.10
    annotation_min_observations: int = 2
    annotated_video_warning: str | None = None
    annotated_video_note: str | None = None
    raw_tracker_ids: int = 0
    merged_track_fragments: int = 0
    identity_engine: str = "video-local object association"
    identity_registry: dict = Field(default_factory=dict)
    vehicle_recognition: dict = Field(default_factory=dict)
    camera_motion_compensation: dict[str, float | int] = Field(default_factory=dict)
    reidentification_models: dict = Field(default_factory=dict)
    duration_seconds: float = 0.0
    objects_by_class: dict[str, int] = Field(default_factory=dict)
    model: str = "YOLOX-Nano (COCO)"
    sampling_interval_seconds: float = 0.25
    warning: str | None = None
    target_search: dict | None = None


class ObjectPathPoint(BaseModel):
    frame_number: int
    timestamp_seconds: float
    x: float
    y: float
    box_width: float
    box_height: float


class ObjectIdentityRead(BaseModel):
    tracking_id: int
    # Defaults keep previously completed analysis jobs readable after rollout.
    object_id: str = ""
    tracklet_count: int = 1
    tracklet_ids: list[int] = Field(default_factory=list)
    identity_confidence: float = 1.0
    identity_method: str = "legacy single tracking segment"
    identity_status: str = "provisional"
    vehicle_make: str | None = None
    vehicle_model: str | None = None
    vehicle_make_confidence: float = 0.0
    vehicle_model_confidence: float = 0.0
    vehicle_make_consistency: float = 0.0
    vehicle_model_consistency: float = 0.0
    vehicle_recognition_model: str | None = None
    vehicle_recognition_observations: int = 0
    vehicle_reid_embedding_samples: int = 0
    class_id: int
    class_name: str
    class_tracking_id: int
    first_seen_seconds: float
    last_seen_seconds: float
    first_seen_frame: int
    last_seen_frame: int
    observation_count: int
    average_confidence: float
    dominant_color: str
    color_consistency: float
    shape_description: str
    aspect_ratio: float
    relative_size_percent: float
    relative_size_label: str
    visual_summary: str
    sample_frame_number: int
    thumbnail_url: str | None = None
    path: list[ObjectPathPoint] = Field(default_factory=list)
    identification_scope: str = "This video only"
    limitations: list[str] = Field(default_factory=list)


class AnalysisJobRead(BaseModel):
    id: str
    video_id: str
    status: str
    created_at: datetime
    message: str
    progress: float = 0.0
    processed_frames: int = 0
    total_frames: int = 0
    detection_count: int = 0
    duration_seconds: float | None = None
    model_name: str | None = None
    summary: AnalysisSummary | None = None
    detections: list[ObjectDetectionRead] = Field(default_factory=list)
    object_profiles: list[ObjectIdentityRead] = Field(default_factory=list)
    detections_truncated: bool = False
    preview_url: str | None = None
    annotated_video_url: str | None = None
    annotated_video_download_url: str | None = None
    error: str | None = None
