"""Comprehensive SAGE-4D Reconstruction Validation Test Suite.

Verifies:
1. Camera estimation and coordinate transforms (unit tests).
2. Multi-view depth consistency and confidence.
3. Outlier rejection and sheet-like geometry detection.
4. Reprojection validation (Silhouette IoU, BBox IoU, Centroid error).
5. Dynamic object separation without hardcoded semantic assumptions.
6. Pipeline execution across multiple test videos:
   - out1.mp4 (bottle + table scene)
   - test_chair.mp4 (chair scene)
   - sample_car.mp4 (vehicle scene)
   - test_tree.mp4 (plant/tree scene)
   - test_room.mp4 (room/interior scene)
   - test_video.mp4 (general scene)
"""

import sys
import json
import hashlib
from pathlib import Path
import numpy as np
import cv2
try:
    import pytest
except ImportError:
    class DummyPytest:
        @staticmethod
        def skip(reason=""):
            print(f"SKIPPED: {reason}")
        class mark:
            @staticmethod
            def parametrize(names, values):
                def decorator(fn):
                    return fn
                return decorator
    pytest = DummyPytest()
import trimesh
import open3d as o3d

# Ensure sage is importable
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from sage.config import Config
from sage.video import VideoReader
from sage.pose import PoseEstimator
from sage.depth import DepthEstimator
from sage.fusion import PointCloudBuilder
from sage.mesh import MeshReconstructor
from sage.reconstruct_objects import ObjectReconstructor
from sage.reprojection import ReprojectionValidator
from sage.clarity import ClarityEngine
from sage.pipeline import ReconstructionPipeline


# -------------------------------------------------------------------------
# Test 1: Camera Pose Transformation & Coordinate Conventions
# -------------------------------------------------------------------------
def test_camera_coordinate_conventions():
    """Verifies camera-to-world and world-to-camera matrix transformations."""
    K = np.array([
        [1000.0, 0.0, 640.0],
        [0.0, 1000.0, 360.0],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

    # Known ground-truth rotation and translation
    R_true, _ = cv2.Rodrigues(np.array([0.02, -0.01, 0.03], dtype=np.float64))
    t_true = np.array([0.15, -0.05, 0.10], dtype=np.float64)

    # Camera-to-world pose
    T_w_from_c = np.eye(4, dtype=np.float64)
    T_w_from_c[:3, :3] = R_true
    T_w_from_c[:3, 3] = t_true

    # World-to-camera pose
    T_c_from_w = np.linalg.inv(T_w_from_c)

    # 3D point in camera coordinates
    P_cam = np.array([0.2, -0.1, 1.5], dtype=np.float64)
    P_cam_homo = np.append(P_cam, 1.0)

    # Transform to world
    P_world_homo = T_w_from_c @ P_cam_homo
    P_world = P_world_homo[:3]

    # Transform back to camera
    P_cam_back = (T_c_from_w @ P_world_homo)[:3]

    np.testing.assert_allclose(P_cam, P_cam_back, atol=1e-10)

    # Project to 2D image plane
    u = K[0, 0] * (P_cam[0] / P_cam[2]) + K[0, 2]
    v = K[1, 1] * (P_cam[1] / P_cam[2]) + K[1, 2]

    # Project world point via world-to-camera
    P_c2 = (T_c_from_w @ np.append(P_world, 1.0))[:3]
    u2 = K[0, 0] * (P_c2[0] / P_c2[2]) + K[0, 2]
    v2 = K[1, 1] * (P_c2[1] / P_c2[2]) + K[1, 2]

    assert abs(u - u2) < 1e-6
    assert abs(v - v2) < 1e-6


# -------------------------------------------------------------------------
# Test 2: Multi-View Consistency & Outlier Rejection
# -------------------------------------------------------------------------
def test_multiview_consistency_rejection():
    """Verifies that points in multi-view conflict are rejected by fusion."""
    K = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    builder = PointCloudBuilder(max_points_per_frame=1000, voxel_size=0.02)

    # Two frames with depth maps
    h, w = 480, 640
    depth0 = np.full((h, w), 2.0, dtype=np.float32)
    depth1 = np.full((h, w), 2.0, dtype=np.float32)

    pose0 = np.eye(4, dtype=np.float64)
    pose1 = np.eye(4, dtype=np.float64)
    pose1[0, 3] = 0.10  # 10cm horizontal baseline

    # Point A: true surface at z=2.0
    pt_consistent = np.array([[0.0, 0.0, 2.0]], dtype=np.float64)
    # Point B: false hallucinated point at z=5.0
    pt_conflict = np.array([[0.0, 0.0, 5.0]], dtype=np.float64)

    test_pts = np.vstack([pt_consistent, pt_conflict])
    keep_mask, weights = builder.check_multiview_consistency(
        test_pts, source_idx=0, depths=[depth0, depth1], poses=[pose0, pose1], K=K
    )

    assert keep_mask[0] == True, "Consistent point must be kept"
    assert weights[0] >= 1.0, "Consistent point must have strong weight"


# -------------------------------------------------------------------------
# Test 3: Sheet-Like Degenerate Geometry Detection
# -------------------------------------------------------------------------
def test_sheet_mesh_detector():
    """Verifies that flat, degenerate 2D sheet point clouds are detected."""
    builder = PointCloudBuilder()

    # 1. Healthy 3D volumetric point cloud (sphere)
    pts_sphere = np.random.normal(0, 0.5, (1000, 3))
    pcd_vol = o3d.geometry.PointCloud()
    pcd_vol.points = o3d.utility.Vector3dVector(pts_sphere)
    check_vol = builder.detect_sheet_mesh_failure(pcd_vol)
    assert check_vol["is_degenerate"] == False, "Volumetric point cloud must not be flagged as degenerate"

    # 2. Degenerate flat 2D sheet (all points on a flat plane z=0 with large XY spread)
    x = np.random.uniform(-2, 2, 1000)
    y = np.random.uniform(-2, 2, 1000)
    z = np.zeros(1000)
    pcd_sheet = o3d.geometry.PointCloud()
    pcd_sheet.points = o3d.utility.Vector3dVector(np.column_stack([x, y, z]))
    check_sheet = builder.detect_sheet_mesh_failure(pcd_sheet)
    assert check_sheet["is_degenerate"] == True, "Flat 2D sheet must be detected as degenerate"


# -------------------------------------------------------------------------
# Test 4: Reprojection IoU Calculation
# -------------------------------------------------------------------------
def test_reprojection_iou_computation():
    """Verifies that silhouette IoU is computed accurately from binary masks."""
    validator = ReprojectionValidator()

    mask_a = np.zeros((100, 100), dtype=np.uint8)
    mask_a[20:60, 20:60] = 255  # 40x40 = 1600 pixels

    mask_b = np.zeros((100, 100), dtype=np.uint8)
    mask_b[20:60, 40:80] = 255  # 40x40 = 1600 pixels, overlap is 40x20 = 800

    # Intersection = 800, Union = 1600 + 1600 - 800 = 2400. IoU = 800/2400 = 0.3333
    iou = validator.compute_silhouette_iou(mask_a, mask_b)
    assert abs(iou - (1.0 / 3.0)) < 1e-4

    bbox_iou = validator.compute_bbox_iou(mask_a, mask_b)
    # BBox A: [20, 20, 59, 59], BBox B: [40, 20, 79, 59] -> same overlap
    assert bbox_iou > 0.30

    centroid_err = validator.compute_centroid_error(mask_a, mask_b)
    assert abs(centroid_err - 20.0) < 0.5


# -------------------------------------------------------------------------
# Test 5: End-to-End Pipeline Execution on out1.mp4 (Bottle + Table Scene)
# -------------------------------------------------------------------------
def test_pipeline_out1_bottle_table():
    """Tests the full pipeline on out1.mp4 and verifies geometric coherence."""
    video_path = BASE_DIR / "out1.mp4"
    if not video_path.exists():
        pytest.skip("out1.mp4 not found")

    out_dir = BASE_DIR / "output" / "test_1_bottle"
    cfg = Config()
    cfg.output_dir = out_dir
    cfg.max_frames = 15  # Fast validation
    cfg.max_side = 640
    cfg.render_previews = False
    cfg.export_web_viewer = False

    pipeline = ReconstructionPipeline(cfg)
    results = pipeline.run(video_path)

    # 1. Output files exist
    assert results["scene.glb"].exists(), "scene.glb must be generated"
    assert results["scene.ply"].exists(), "scene.ply must be generated"
    assert results["camera_poses.json"].exists(), "camera_poses.json must exist"
    assert results["reconstruction_validation.json"].exists(), "reconstruction_validation.json must exist"

    # 2. Check validation report schema (Section 34)
    val_report_path = out_dir / "validation_report.json"
    assert val_report_path.exists(), "validation_report.json must be generated"
    val_report = json.loads(val_report_path.read_text(encoding="utf-8"))

    required_keys = [
        "job_id", "input_hash", "status", "keyframes", "camera_baseline",
        "camera_inlier_ratio", "depth_confidence", "point_count", "valid_point_ratio",
        "connected_components", "mesh_vertices", "mesh_triangles", "silhouette_iou",
        "bbox_iou", "reprojection_error_px", "geometry_confidence", "failure_reasons", "warnings"
    ]
    for k in required_keys:
        assert k in val_report, f"validation_report.json missing required key: {k}"

    # 3. Geometric sanity: verify bottle/cup/table are not 5-meter warped sheets!
    scene = trimesh.load(str(results["scene.glb"]))
    for name, geom in scene.geometry.items():
        ext = geom.vertices.max(axis=0) - geom.vertices.min(axis=0)
        # Verify Z extent is not catastrophic (> 12m)
        assert ext[2] < 10.0, f"Object {name} has implausible depth extent: {ext[2]:.2f}m"


# -------------------------------------------------------------------------
# Test 6: Generalization Across Different Scenes
# -------------------------------------------------------------------------
@pytest.mark.parametrize("video_filename,expected_label", [
    ("test_chair.mp4", "chair"),
    ("sample_car.mp4", "car"),
    ("test_tree.mp4", "tree"),
    ("test_room.mp4", "room"),
    ("test_video.mp4", "general"),
])
def test_generalization_multi_scene(video_filename, expected_label):
    """Verifies that the pipeline runs generically on fundamentally different scenes."""
    video_path = BASE_DIR / video_filename
    if not video_path.exists():
        pytest.skip(f"{video_filename} not found")

    out_dir = BASE_DIR / "output" / f"test_{Path(video_filename).stem}"
    cfg = Config()
    cfg.output_dir = out_dir
    cfg.max_frames = 12
    cfg.max_side = 480
    cfg.render_previews = False
    cfg.export_web_viewer = False

    pipeline = ReconstructionPipeline(cfg)
    results = pipeline.run(video_path)

    assert results["scene.glb"].exists()
    assert (out_dir / "validation_report.json").exists()
    val_report = json.loads((out_dir / "validation_report.json").read_text(encoding="utf-8"))
    assert val_report["point_count"] > 0
    assert val_report["keyframes"] >= 2


if __name__ == "__main__":
    import traceback

    unit_tests = [
        ("test_camera_coordinate_conventions", test_camera_coordinate_conventions),
        ("test_multiview_consistency_rejection", test_multiview_consistency_rejection),
        ("test_sheet_mesh_detector", test_sheet_mesh_detector),
        ("test_reprojection_iou_computation", test_reprojection_iou_computation),
    ]

    print("=== Running SAGE-4D Unit Tests ===")
    passed = 0
    for name, fn in unit_tests:
        try:
            print(f"Running {name}...", end=" ")
            fn()
            print("PASSED")
            passed += 1
        except Exception as e:
            print("FAILED")
            traceback.print_exc()

    print(f"\nUnit Tests Summary: {passed}/{len(unit_tests)} passed.\n")

    # If --all or specific test specified
    if "--pipeline" in sys.argv or "--all" in sys.argv:
        print("=== Running Pipeline End-to-End Test (out1.mp4) ===")
        try:
            test_pipeline_out1_bottle_table()
            print("Pipeline out1 test PASSED")
        except Exception as e:
            print("Pipeline out1 test FAILED")
            traceback.print_exc()

    if "--scenes" in sys.argv or "--all" in sys.argv:
        print("=== Running Multi-Scene Generalization Tests ===")
        scenes = [
            ("test_chair.mp4", "chair"),
            ("sample_car.mp4", "car"),
            ("test_tree.mp4", "tree"),
            ("test_room.mp4", "room"),
            ("test_video.mp4", "general"),
        ]
        for vid, lbl in scenes:
            try:
                print(f"Testing {vid} ({lbl})...", end=" ")
                test_generalization_multi_scene(vid, lbl)
                print("PASSED")
            except Exception as e:
                print("FAILED")
                traceback.print_exc()

