"""Pydantic schemas for VEYRA Web API."""
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field


class ReconstructionConfigRequest(BaseModel):
    job_id: str
    mode: str = Field(default="environment", description="'environment' or 'object'")
    target: Optional[str] = Field(default=None, description="Target object class, e.g. car, chair, bottle")
    max_frames: int = Field(default=60, ge=10, le=200)
    max_side: int = Field(default=1280, ge=320, le=2160)
    near_depth: float = Field(default=0.02, ge=0.001, le=10.0)
    far_depth: float = Field(default=25.0, ge=1.0, le=250.0)
    voxel_size: float = Field(default=0.02, ge=0.005, le=0.2)
    poisson_depth: int = Field(default=9, ge=6, le=12)
    min_segment_conf: float = Field(default=0.30, ge=0.1, le=0.95)
    render_previews: bool = True
    export_web_viewer: bool = True


class PipelineMetrics(BaseModel):
    frames_processed: Optional[int] = None
    total_frames: Optional[int] = None
    frames_segmented: Optional[int] = None
    segmentation_confidence: Optional[float] = None
    feature_matches: Optional[int] = None
    point_count: Optional[int] = None
    voxel_size: Optional[float] = None
    vertices: Optional[int] = None
    triangles: Optional[int] = None
    clarity_score: Optional[float] = None
    status: Optional[str] = None
    elapsed_seconds: Optional[float] = None
    gpu_name: Optional[str] = None
    gpu_memory_used: Optional[str] = None


class ProgressEvent(BaseModel):
    event: str = "progress"
    job_id: str
    stage_id: str
    stage_name: str
    stage_number: int
    total_stages: int = 8
    progress: float  # 0.0 to 1.0
    message: str
    metrics: Dict[str, Any] = Field(default_factory=dict)


class JobErrorDetails(BaseModel):
    stage: str
    what_happened: str
    why: str
    suggested_action: str
    traceback_details: Optional[str] = None


class JobStatusResponse(BaseModel):
    job_id: str
    status: str  # "queued", "running", "completed", "failed", "cancelled"
    stage_id: Optional[str] = None
    stage_name: Optional[str] = None
    stage_number: Optional[int] = None
    total_stages: int = 8
    progress: float = 0.0
    message: Optional[str] = None
    metrics: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[JobErrorDetails] = None
    created_at: float
    updated_at: float
    video_filename: Optional[str] = None
    video_metadata: Optional[Dict[str, Any]] = None
    artifacts: Dict[str, str] = Field(default_factory=dict)


class SystemStatusResponse(BaseModel):
    system_online: bool = True
    gpu_available: bool
    gpu_name: Optional[str] = None
    cuda_version: Optional[str] = None
    torch_version: str
    python_version: str
    backend_status: str
    models_ready: Dict[str, bool] = Field(default_factory=dict)
    active_jobs_count: int = 0
