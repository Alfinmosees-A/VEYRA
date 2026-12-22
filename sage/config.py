from dataclasses import dataclass
from pathlib import Path

@dataclass
class Config:
    mode: str = "environment"  # "environment" (total scene) or "object" (isolated target)
    output_dir: Path = Path("output")
    max_frames: int = 80
    max_side: int = 1280
    target: str | None = "building"  # Default target to building for structural scenes
    primary_target: str = "Building"
    yolo_model: str = "yolo11x-seg.pt"
    depth_model: str = "depth-anything/Depth-Anything-V2-Small-hf"
    min_segment_conf: float = 0.30
    min_frames_required: int = 4
    max_points_per_frame: int = 25000
    near_depth: float = 0.02
    far_depth: float = 20.0
    voxel_size: float = 0.02
    poisson_depth: int = 9
    preserve_components: bool = True
    render_previews: bool = True
    preview_size: int = 800
    export_web_viewer: bool = True
    reprojection_min_silhouette_iou: float = 0.40
    reprojection_min_bbox_iou: float = 0.45
    reprojection_max_refinement_attempts: int = 3
    reprojection_sample_frames: int = 5
    min_view_count: int = 2
    keyframe_overlap_target: float = 0.70
    bundle_adjustment_window: int = 5
    depth_cross_check: bool = True
    planar_regularization: bool = True
    max_reproj_error_px: float = 3.0
    auto_retry_on_failure: bool = True
    fov_degrees: float = 60.0
    reconstruction_method: str = "adaptive"
    enable_sky_filtering: bool = True
    temporal_smoothing: bool = True
    use_tsdf_fusion: bool = True
    tsdf_voxel_length: float = 0.020
    tsdf_sdf_trunc: float = 0.08
    enforce_volumetric_thickness: bool = True
    min_thickness_ratio: float = 0.08
    max_rotation_step_deg: float = 8.0
    max_roll_deg: float = 15.0

