"""
Reserved adapter for the research-grade upgrade.

Recommended production path:
video -> COLMAP feature extraction -> matching -> sparse model ->
dense stereo -> fused depth -> SAGE semantic/uncertainty world model.

The current POC uses the lightweight PoseEstimator so it can run without
requiring a separate COLMAP installation.
"""
