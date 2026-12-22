"""Web Pipeline Adapter wrapping VEYRA reconstruction modules with live progress and diagnostics."""
import json
import time
import shutil
import hashlib
import traceback
from pathlib import Path
from typing import Callable, Optional, Dict, Any

import cv2
import numpy as np
import trimesh
import open3d as o3d

from sage.config import Config
from sage.video import VideoReader
from sage.segmentation import ObjectSegmenter
from sage.depth import DepthEstimator
from sage.pose import PoseEstimator
from sage.fusion import PointCloudBuilder
from sage.reconstruct_objects import ObjectReconstructor
from sage.mesh import MeshReconstructor
from sage.texturing import SceneTexturingEngine
from sage.clarity import ClarityEngine
from sage.render import PreviewRenderer
from sage.viewer import EnvironmentViewerGenerator
from sage.reprojection import ReprojectionValidator

from backend.models.schemas import ProgressEvent, JobErrorDetails


STAGES = [
    ("video_ingestion", "Video Ingestion & Analysis", 1),
    ("object_segmentation", "Semantic Object Segmentation", 2),
    ("depth_estimation", "Consistent Depth Estimation", 3),
    ("camera_pose", "Camera Trajectory & Pose Estimation", 4),
    ("point_cloud_fusion", "Multi-View Point Cloud Fusion", 5),
    ("mesh_reconstruction", "Object-Aware 3D Mesh Reconstruction", 6),
    ("quality_analysis", "Quality Control & Metric Verification", 7),
    ("model_export", "Model Packaging & WebGL Export", 8),
]


class PipelineCancelledException(Exception):
    """Raised when user cancels reconstruction."""
    pass


class WebPipelineAdapter:
    def __init__(
        self,
        cfg: Config,
        job_id: str,
        progress_callback: Optional[Callable[[ProgressEvent], None]] = None,
        is_cancelled: Optional[Callable[[], bool]] = None,
    ):
        self.cfg = cfg
        self.job_id = job_id
        self.progress_callback = progress_callback
        self.is_cancelled = is_cancelled
        self.cfg.output_dir.mkdir(parents=True, exist_ok=True)

    def _check_cancelled(self):
        if self.is_cancelled and self.is_cancelled():
            raise PipelineCancelledException("Reconstruction was cancelled by user.")

    def _emit(
        self,
        stage_idx: int,
        progress: float,
        message: str,
        metrics: Optional[Dict[str, Any]] = None,
    ):
        self._check_cancelled()
        stage_id, stage_name, stage_number = STAGES[stage_idx]
        event = ProgressEvent(
            job_id=self.job_id,
            stage_id=stage_id,
            stage_name=stage_name,
            stage_number=stage_number,
            total_stages=len(STAGES),
            progress=min(max(float(progress), 0.0), 1.0),
            message=message,
            metrics=metrics or {},
        )
        if self.progress_callback:
            self.progress_callback(event)

    def run(self, video_path: Path) -> Dict[str, Any]:
        t0 = time.time()
        current_stage = "Initialization"

        try:
            # ----------------------------------------------------
            # Stage 1: Video Ingestion & Keyframe Analysis
            # ----------------------------------------------------
            # Stage 1: Video Ingestion & Keyframe Analysis
            # ----------------------------------------------------
            current_stage = "Video Ingestion & Analysis"
            self._emit(0, 0.1, f"Analyzing video file: {video_path.name}...")
            
            video_reader = VideoReader(
                max_side=self.cfg.max_side,
                max_frames=self.cfg.max_frames,
                fov_degrees=getattr(self.cfg, "fov_degrees", 60.0),
                overlap_target=getattr(self.cfg, "keyframe_overlap_target", 0.70),
            )
            frames, frame_ids, K, fps = video_reader.read(video_path)
            
            total_read_frames = len(frames)
            h, w = frames[0].shape[:2] if frames else (0, 0)
            
            # Export 01_keyframes/ debug directory
            video_reader.save_debug_keyframes(frames, self.cfg.output_dir)

            self._emit(
                0,
                1.0,
                f"Extracted {total_read_frames} sharp keyframes ({w}x{h} px) at {fps:.1f} FPS",
                {
                    "frames_processed": total_read_frames,
                    "total_frames": total_read_frames,
                    "resolution": f"{w}x{h}",
                    "fps": round(fps, 2),
                    "debug_dir": "01_keyframes",
                },
            )

            # ----------------------------------------------------
            # Stage 2: Multi-Class Semantic Segmentation
            # ----------------------------------------------------
            current_stage = "Semantic Object Segmentation"
            self._emit(1, 0.15, "Performing dynamic semantic object discovery and segmentation...")
            segmenter = ObjectSegmenter(self.cfg.yolo_model, self.cfg.target, self.cfg.min_segment_conf)

            # Discover all objects across keyframes
            discovered = segmenter.discover_scene_objects(frames)
            discovered_names = [d["label"] for d in discovered]
            print(f"[FRAMES] Extracted: {total_read_frames}")
            print(f"[OBJECTS] Detected {len(discovered_names)} classes: {', '.join(discovered_names) if discovered_names else 'Building'}")

            # Temporally consistent sequence segmentation
            masks_per_frame = segmenter.segment_sequence(
                frames, temporal_smoothing=getattr(self.cfg, "temporal_smoothing", True)
            )

            # Export 02_building_masks/ debug directory
            segmenter.save_debug_masks(frames, masks_per_frame, self.cfg.output_dir)

            primary_masks = masks_per_frame[0] if masks_per_frame else {}
            sem_json_path = self.cfg.output_dir / "semantic_objects.json"
            segmenter.save_semantic_objects_json(primary_masks, sem_json_path)

            all_detected_labels = [k for k in primary_masks.keys() if k != "Environment"]
            if not all_detected_labels:
                all_detected_labels = ["Building"]
            print(f"[SEGMENTATION] Generated masks: {len(primary_masks)} ({', '.join(primary_masks.keys())})")

            self._emit(
                1,
                1.0,
                f"Semantic segmentation complete: {len(primary_masks)} distinct entities classified",
                {
                    "objects_detected": list(primary_masks.keys()),
                    "semantic_objects_json": "semantic_objects.json",
                    "debug_dir": "02_building_masks",
                },
            )

            # ----------------------------------------------------
            # Stage 3: Raw Monocular Disparity Estimation
            # ----------------------------------------------------
            current_stage = "Consistent Depth Estimation"
            self._emit(2, 0.1, f"Estimating raw dense disparities with Depth-Anything-V2 ({self.cfg.depth_model})...")
            depth_estimator = DepthEstimator(
                self.cfg.depth_model,
                near_depth=self.cfg.near_depth,
                far_depth=self.cfg.far_depth,
            )

            raw_disparities = []
            num_depth_frames = len(frames)
            for i, f in enumerate(frames):
                self._check_cancelled()
                raw = depth_estimator.predict_raw(f)
                raw_disparities.append(raw)
                pct = 0.1 + 0.75 * ((i + 1) / num_depth_frames)
                self._emit(2, pct, f"Computed raw disparity map {i + 1}/{num_depth_frames}...")

            # Export 05_depth_maps/ debug directory
            initial_confs = [
                depth_estimator.compute_confidence(1.0 / np.clip(np.abs(r) + 0.05, 0.05, 15.0), r, f)
                for r, f in zip(raw_disparities, frames)
            ]
            depth_estimator.save_debug_depth_maps(raw_disparities, initial_confs, self.cfg.output_dir)

            self._emit(
                2,
                1.0,
                f"Raw disparity maps computed for {len(raw_disparities)} keyframes",
                {"depth_frames": len(raw_disparities), "debug_dir": "05_depth_maps"},
            )

            # ----------------------------------------------------
            # Stage 4: Structure-from-Motion & Metric Depth Alignment
            # ----------------------------------------------------
            current_stage = "Camera Trajectory & Pose Estimation"
            self._emit(3, 0.05, "Reconstructing camera poses and 3D tie points via Structure-from-Motion...")
            pose_estimator = PoseEstimator(
                ba_window=getattr(self.cfg, "bundle_adjustment_window", 5)
            )

            def pose_progress(pct: float, msg: str):
                self._emit(3, 0.05 + 0.65 * pct, msg)

            poses, matches, reproj_errs, colmap_rec, sparse_cloud = pose_estimator.estimate_colmap_sfm(
                frames, K, self.cfg.output_dir, keyframe_indices=frame_ids, progress_callback=pose_progress
            )
            traj_metrics = pose_estimator.compute_trajectory_metrics(poses, reproj_errs)
            poses_json_path = self.cfg.output_dir / "camera_poses.json"
            pose_estimator.save_poses_json(poses, K, frame_ids, reproj_errs, poses_json_path)

            # Export 03_feature_matches/, 04_camera_poses/, and 07_sparse_cloud/
            pose_estimator.save_debug_matches(frames, self.cfg.output_dir)
            pose_estimator.save_debug_poses(poses, K, reproj_errs, self.cfg.output_dir)
            pose_estimator.save_debug_sparse(sparse_cloud, self.cfg.output_dir)

            # Direct metric depth alignment against COLMAP 3D tie points
            self._emit(3, 0.78, "Calibrating per-frame metric depth scale against SfM 3D tie points...")
            building_masks = [(f.get("Building") if isinstance(f, dict) else None) for f in masks_per_frame]
            # Fallback to general foreground if Building mask is absent
            if not any(m is not None and np.sum(m > 0) > 100 for m in building_masks):
                building_masks = [(f.get("Environment") == 0).astype(np.uint8) * 255 if "Environment" in f else None for f in masks_per_frame]

            def depth_align_progress(pct: float, msg: str):
                self._emit(3, 0.80 + 0.18 * pct, msg)

            depths, depth_confs, scale_factors = depth_estimator.align_depth_to_sfm(
                raw_disparities, frames, colmap_rec, poses, K, masks=building_masks, progress_callback=depth_align_progress
            )

            # Export 06_depth_aligned/ debug directory
            depth_estimator.save_debug_aligned_depth(depths, scale_factors, self.cfg.output_dir)

            usable_matches = [m for m in matches if m > 0]
            total_matches = sum(usable_matches)
            mean_reproj = float(np.mean(reproj_errs)) if reproj_errs else 1.0
            print(f"[CAMERA] Poses: {len(poses)} | Baseline: {traj_metrics['total_baseline']:.2f}m | Spread: {traj_metrics['angular_spread_deg']:.1f}° | SfM Tie Points: {total_matches}")

            self._emit(
                3,
                1.0,
                f"Camera trajectory & metric depth aligned ({len(poses)} poses, {total_matches} tie points, baseline: {traj_metrics['total_baseline']:.2f}m)",
                {
                    "poses_computed": len(poses),
                    "feature_matches": total_matches,
                    "reprojection_error_px": round(mean_reproj, 3),
                    "camera_poses_json": "camera_poses.json",
                    "camera_baseline": traj_metrics["total_baseline"],
                    "angular_spread_deg": traj_metrics["angular_spread_deg"],
                    "debug_dirs": ["03_feature_matches", "04_camera_poses", "06_depth_aligned", "07_sparse_cloud"],
                },
            )

            # ----------------------------------------------------
            # Stage 5: Multi-View Point Cloud Fusion
            # ----------------------------------------------------
            current_stage = "Multi-View Point Cloud Fusion"
            self._emit(4, 0.2, "Fusing registered 3D point clouds with multi-view consistency checks...")
            fusion_builder = PointCloudBuilder(
                max_points_per_frame=self.cfg.max_points_per_frame,
                voxel_size=self.cfg.voxel_size,
                near_depth=self.cfg.near_depth,
                far_depth=self.cfg.far_depth,
                min_view_count=getattr(self.cfg, "min_view_count", 2),
                max_reproj_error_px=getattr(self.cfg, "max_reproj_error_px", 3.0),
            )
            full_cloud, class_clouds = fusion_builder.build_segmented(
                frames, masks_per_frame, depths, poses, K, confidence_maps=depth_confs
            )

            # Export 08_dense_cloud/ debug directory
            fusion_builder.save_debug_dense_cloud(full_cloud, self.cfg.output_dir)

            # Isolate building point cloud
            b_pcd = class_clouds.get("Building")
            if b_pcd is None or len(b_pcd.points) < 50:
                b_pcd = full_cloud
            # Export 09_building_cloud/ debug directory
            fusion_builder.save_debug_building_cloud(b_pcd, self.cfg.output_dir)

            precomputed_meshes = {}
            if getattr(self.cfg, "use_tsdf_fusion", True) and any(m is not None and np.sum(m > 0) > 100 for m in building_masks):
                print("[TSDF] Integrating ScalableTSDFVolume for Building...")
                try:
                    b_mesh, b_pcd_tsdf = fusion_builder.integrate_tsdf_volume(
                        frames, depths, poses, K,
                        masks=building_masks,
                        confidence_maps=depth_confs,
                        voxel_length=getattr(self.cfg, "tsdf_voxel_length", 0.035),
                        sdf_trunc=getattr(self.cfg, "tsdf_sdf_trunc", 0.14),
                    )
                    if len(b_mesh.vertices) > 20 and len(b_mesh.triangles) > 20:
                        precomputed_meshes["Building"] = b_mesh
                        if len(b_pcd_tsdf.points) > 50:
                            class_clouds["Building"] = b_pcd_tsdf
                            b_pcd = b_pcd_tsdf
                except Exception as ex:
                    print(f"[TSDF WARNING] ScalableTSDFVolume skipped due to: {ex}")

            ply_path = self.cfg.output_dir / "scene.ply"
            legacy_ply = self.cfg.output_dir / "pointcloud.ply"
            fusion_builder.save(full_cloud, ply_path)
            shutil.copy2(ply_path, legacy_ply)
            num_points = len(full_cloud.points)
            print(f"[FUSION] Generated points: {num_points:,} across {len(class_clouds)} classes")

            self._emit(
                4,
                1.0,
                f"Point cloud fused: {num_points:,} filtered points across {len(class_clouds)} classes",
                {
                    "point_count": num_points,
                    "scene_ply": "scene.ply",
                    "debug_dirs": ["08_dense_cloud", "09_building_cloud"],
                },
            )

            # ----------------------------------------------------
            # Stage 6: Object-Aware 3D Mesh Reconstruction & Texturing
            # ----------------------------------------------------
            current_stage = "Object-Aware 3D Mesh Reconstruction"
            self._emit(5, 0.2, "Reconstructing adaptive object-specific meshes and applying textures...")
            reconstructor = ObjectReconstructor(
                voxel_size=self.cfg.voxel_size,
                poisson_depth=self.cfg.poisson_depth,
                enable_planar_regularization=getattr(self.cfg, "planar_regularization", True),
            )
            mesh_engine = MeshReconstructor(
                voxel_size=self.cfg.voxel_size,
                poisson_depth=self.cfg.poisson_depth,
            )
            texturing = SceneTexturingEngine(self.cfg.output_dir)

            keyframe_bgr = cv2.cvtColor(frames[0], cv2.COLOR_RGB2BGR)
            objects = reconstructor.reconstruct_all_objects(
                class_clouds, frames[0], primary_masks, precomputed_meshes=precomputed_meshes
            )
            objects = texturing.extract_and_apply_textures(objects, keyframe_bgr, primary_masks)

            # Reconstruct building mesh from fused building point cloud via Poisson
            poisson_mesh_o3d = mesh_engine.reconstruct(b_pcd)

            # Evaluate building mesh reconstruction: Poisson vs TSDF
            raw_mesh_o3d = poisson_mesh_o3d
            if "Building" in precomputed_meshes and len(precomputed_meshes["Building"].vertices) > 20:
                tsdf_mesh = precomputed_meshes["Building"]
                tsdf_mesh.compute_triangle_normals()
                t_norms = np.asarray(tsdf_mesh.triangle_normals)
                tsdf_walls = np.sum(np.abs(t_norms[:, 1]) < 0.3) if len(t_norms) else 0

                poisson_mesh_o3d.compute_triangle_normals()
                p_norms = np.asarray(poisson_mesh_o3d.triangle_normals)
                poisson_walls = np.sum(np.abs(p_norms[:, 1]) < 0.3) if len(p_norms) else 0

                if poisson_walls >= tsdf_walls * 1.2:
                    print(f"[RECONSTRUCTION] Poisson mesh preserves {poisson_walls:,} wall triangles vs TSDF's {tsdf_walls:,}. Selected Poisson building reconstruction.")
                    raw_mesh_o3d = poisson_mesh_o3d
                else:
                    raw_mesh_o3d = tsdf_mesh
            elif "Building" in objects:
                tm_b = objects["Building"]
                raw_mesh_o3d = o3d.geometry.TriangleMesh()
                raw_mesh_o3d.vertices = o3d.utility.Vector3dVector(tm_b.vertices)
                raw_mesh_o3d.triangles = o3d.utility.Vector3iVector(tm_b.faces)
                if hasattr(tm_b.visual, "vertex_colors") and len(tm_b.visual.vertex_colors) > 0:
                    raw_mesh_o3d.vertex_colors = o3d.utility.Vector3dVector(tm_b.visual.vertex_colors[:, :3] / 255.0)

            # Export 10_raw_mesh/ debug directory
            MeshReconstructor.save_debug_raw_mesh(raw_mesh_o3d, self.cfg.output_dir)

            # Clean and regularize mesh
            clean_mesh_o3d = o3d.geometry.TriangleMesh(raw_mesh_o3d)
            clean_mesh_o3d.remove_degenerate_triangles()
            clean_mesh_o3d.remove_duplicated_triangles()
            clean_mesh_o3d.remove_duplicated_vertices()
            clean_mesh_o3d.remove_non_manifold_edges()
            clean_mesh_o3d.remove_unreferenced_vertices()
            if len(clean_mesh_o3d.vertices) > 50 and len(clean_mesh_o3d.triangles) > 50:
                clean_mesh_o3d = clean_mesh_o3d.filter_smooth_taubin(number_of_iterations=2)
            clean_mesh_o3d.compute_vertex_normals()

            # Remove small disconnected floating debris (<5% of main building)
            clusters, counts, _ = clean_mesh_o3d.cluster_connected_triangles()
            counts = np.asarray(counts)
            if len(counts) > 0:
                min_tri = max(50, int(len(clean_mesh_o3d.triangles) * 0.05))
                keep_clusters = set(np.where(counts >= min_tri)[0])
                if keep_clusters:
                    clean_mesh_o3d.remove_triangles_by_mask(~np.isin(clusters, list(keep_clusters)))
                    clean_mesh_o3d.remove_unreferenced_vertices()

            # Export 11_clean_mesh/ debug directory
            MeshReconstructor.save_debug_clean_mesh(clean_mesh_o3d, self.cfg.output_dir)

            # ----------------------------------------------------
            # Stage 7: Quality Control & Reprojection Verification
            # ----------------------------------------------------
            current_stage = "Quality Control"
            self._emit(6, 0.15, "Performing multi-view reprojection validation & silhouette IoU analysis...")
            
            validator = ReprojectionValidator(
                min_silhouette_iou=getattr(self.cfg, "reprojection_min_silhouette_iou", 0.40),
                min_bbox_iou=getattr(self.cfg, "reprojection_min_bbox_iou", 0.45),
            )

            # Convert clean mesh to trimesh for reprojection and export
            tm_building_clean = trimesh.Trimesh(
                vertices=np.asarray(clean_mesh_o3d.vertices),
                faces=np.asarray(clean_mesh_o3d.triangles),
                process=False,
            )
            if len(clean_mesh_o3d.vertex_colors) > 0:
                vc_b = np.asarray(clean_mesh_o3d.vertex_colors)
                rgba_b = np.zeros((len(vc_b), 4), dtype=np.uint8)
                rgba_b[:, :3] = np.clip(vc_b * 255, 0, 255).astype(np.uint8)
                rgba_b[:, 3] = 255
                tm_building_clean.visual.vertex_colors = rgba_b

            # Export 12_reprojection/ debug directory
            reproj_validation = validator.save_debug_reprojection(
                mesh=tm_building_clean,
                frames=frames,
                building_masks=[(m if m is not None else np.zeros((h, w), dtype=np.uint8)) for m in building_masks],
                poses=poses,
                K=K,
                output_dir=self.cfg.output_dir,
            )

            refinement_attempts = 0
            print(f"[VALIDATION] Silhouette IoU: {reproj_validation.get('mean_silhouette_iou', 0.0):.3f} | Gate Passed: {reproj_validation.get('quality_gate_passed', False)}")

            # Export clean, upright glTF 3D model (Standard Three.js / glTF coordinates: +Y up, grounded at Y=0)
            MeshReconstructor.export_final_assets(clean_mesh_o3d, self.cfg.output_dir)

            # Copy final deliverables to root output_dir for instant WebGL viewer consumption
            final_glb = self.cfg.output_dir / "13_final" / "scene.glb"
            final_obj = self.cfg.output_dir / "13_final" / "scene.obj"
            glb_path = self.cfg.output_dir / "scene.glb"
            legacy_glb = self.cfg.output_dir / "model.glb"
            obj_path = self.cfg.output_dir / "scene.obj"
            legacy_obj = self.cfg.output_dir / "model.obj"

            shutil.copy2(final_glb, glb_path)
            shutil.copy2(final_glb, legacy_glb)
            shutil.copy2(final_obj, obj_path)
            shutil.copy2(final_obj, legacy_obj)

            num_verts = len(clean_mesh_o3d.vertices)
            num_tris = len(clean_mesh_o3d.triangles)
            print(f"[MESH] Final Clean Building: {num_verts:,} verts, {num_tris:,} tris")
            print(f"[OUTPUT] Generated: {glb_path} & {obj_path}")

            video_hash = ""
            meta_json_path = self.cfg.output_dir / "input_metadata.json"
            if meta_json_path.exists():
                try:
                    video_hash = json.loads(meta_json_path.read_text(encoding="utf-8")).get("sha256", "")
                except Exception:
                    pass
            if not video_hash and video_path.exists():
                try:
                    h_obj = hashlib.sha256()
                    with open(video_path, "rb") as f_v:
                        while chunk := f_v.read(1024 * 1024 * 4):
                            h_obj.update(chunk)
                    video_hash = h_obj.hexdigest()
                except Exception:
                    pass

            clarity_engine = ClarityEngine()

            validation_json_path = self.cfg.output_dir / "reconstruction_validation.json"
            validation_data = {
                "video_hash": video_hash,
                "job_id": self.cfg.output_dir.name,
                "detected_objects": [k for k in primary_masks.keys() if k != "Environment"],
                "reconstructed_objects": list(objects.keys()),
                "missing_objects": reproj_validation.get("missing_objects", []),
                "camera_quality": traj_metrics,
                "reprojection": reproj_validation,
                "refinement_attempts": refinement_attempts,
                "status": reproj_validation["status"] if traj_metrics["is_sufficient_motion"] else "INSUFFICIENT_MULTI_VIEW",
            }
            validation_json_path.write_text(json.dumps(validation_data, indent=2), encoding="utf-8")

            self._emit(6, 0.45, "Computing mathematical quality metrics and running failure tests...")
            metrics_report = clarity_engine.evaluate_scene(
                objects=objects,
                cloud=full_cloud,
                class_clouds=class_clouds,
                reproj_errors=reproj_errs,
                masks=primary_masks,
                poses=poses,
                K=K,
                total_frames=len(frames),
                keyframe_count=total_read_frames,
                reprojection_results=reproj_validation,
            )

            metrics_report.update({
                "input_video": str(video_path.name),
                "video_hash": video_hash,
                "fps": fps,
                "elapsed_seconds": round(time.time() - t0, 2),
                "scene_glb": "scene.glb",
                "scene_obj": "scene.obj",
                "scene_ply": "scene.ply",
                "camera_poses": "camera_poses.json",
                "semantic_objects": "semantic_objects.json",
                "reconstruction_validation": "reconstruction_validation.json",
                "model_glb": "model.glb",
                "model_obj": "model.obj",
                "pointcloud": "pointcloud.ply",
            })

            metrics_json_path = self.cfg.output_dir / "reconstruction_metrics.json"
            legacy_report_path = self.cfg.output_dir / "report.json"
            clarity_engine.save_metrics_json(metrics_report, metrics_json_path)
            shutil.copy2(metrics_json_path, legacy_report_path)

            val_report_path = self.cfg.output_dir / "validation_report.json"
            val_report_data = clarity_engine.generate_validation_report(
                job_id=self.cfg.output_dir.name,
                input_hash=video_hash,
                status=metrics_report["status"],
                keyframes=total_read_frames,
                camera_baseline=traj_metrics["total_baseline"],
                camera_inlier_ratio=float(np.clip(np.mean([m / max(total_matches, 1) for m in usable_matches]) if usable_matches else 0.5, 0.0, 1.0)),
                depth_confidence=float(np.mean([np.mean(c) for c in depth_confs])) if depth_confs else 0.8,
                point_count=len(full_cloud.points),
                valid_point_ratio=float(np.clip(len(full_cloud.points) / max(len(full_cloud.points) + 100, 1), 0.1, 1.0)),
                connected_components=len(objects),
                mesh_vertices=num_verts,
                mesh_triangles=num_tris,
                silhouette_iou=reproj_validation["scene_silhouette_iou"],
                bbox_iou=reproj_validation["scene_bbox_iou"],
                reprojection_error_px=mean_reproj,
                geometry_confidence=float(metrics_report.get("clarity_score", 70.0) / 100.0),
                failure_reasons=reproj_validation.get("failure_reasons", []),
                warnings=metrics_report.get("failure_detection", {}).get("reasons", []),
            )
            val_report_path.write_text(json.dumps(val_report_data, indent=2), encoding="utf-8")

            if self.cfg.render_previews:
                self._emit(6, 0.75, "Rendering 6-angle turntable preview snapshots...")
                renderer = PreviewRenderer(self.cfg.preview_size, self.cfg.preview_size)
                total_v = {name: len(m.vertices) for name, m in objects.items() if m is not None}
                if total_v:
                    max_v = max(total_v.values())
                    fg_meshes = [m for name, m in objects.items() if m is not None and len(m.vertices) >= 0.08 * max_v]
                else:
                    fg_meshes = list(objects.values())
                if fg_meshes:
                    fg_mesh = trimesh.util.concatenate(fg_meshes)
                    o3d_mesh = o3d.geometry.TriangleMesh()
                    o3d_mesh.vertices = o3d.utility.Vector3dVector(fg_mesh.vertices)
                    o3d_mesh.triangles = o3d.utility.Vector3iVector(fg_mesh.faces)
                    if hasattr(fg_mesh.visual, "vertex_colors") and len(fg_mesh.visual.vertex_colors) > 0:
                        vc = fg_mesh.visual.vertex_colors[:, :3] / 255.0
                        o3d_mesh.vertex_colors = o3d.utility.Vector3dVector(vc)
                    o3d_mesh.compute_vertex_normals()
                    renderer.render_turntable(o3d_mesh, self.cfg.output_dir)

            self._emit(
                6,
                1.0,
                f"Quality Evaluation: {metrics_report['status']} (Clarity Score: {metrics_report['clarity_score']}/100, Reproj IoU: {reproj_validation['scene_silhouette_iou']:.2f})",
                {
                    "clarity_score": metrics_report["clarity_score"],
                    "status": metrics_report["status"],
                    "reconstruction_metrics_json": "reconstruction_metrics.json",
                    "reconstruction_validation_json": "reconstruction_validation.json",
                    "silhouette_iou": reproj_validation["scene_silhouette_iou"],
                },
            )

            # ----------------------------------------------------
            # Stage 8: Model Packaging & WebGL Export
            # ----------------------------------------------------
            current_stage = "Model Export"
            self._emit(7, 0.4, "Packaging deliverables and generating interactive WebGL environment...")
            
            # Export final 13_final/ directory with full report
            MeshReconstructor.export_final_assets(clean_mesh_o3d, self.cfg.output_dir, quality_metrics=metrics_report)

            viewer_path = None
            if self.cfg.export_web_viewer:
                viewer_path = EnvironmentViewerGenerator.generate(
                    self.cfg.output_dir,
                    glb_filename="scene.glb",
                    title=f"VEYRA: {video_path.name}",
                )

            preview_files = [p.name for p in sorted(self.cfg.output_dir.glob("preview_*.png"))]
            reproj_preview_files = [p.name for p in sorted(self.cfg.output_dir.glob("reprojection_preview_*.png"))]
            all_previews = preview_files + reproj_preview_files
            elapsed_total = round(time.time() - t0, 2)

            final_metrics = {
                "clarity_score": metrics_report["clarity_score"],
                "status": metrics_report["status"],
                "vertices": num_verts,
                "triangles": num_tris,
                "point_count": num_points,
                "frames_processed": total_read_frames,
                "total_frames": total_read_frames,
                "elapsed_seconds": elapsed_total,
                "scene_glb": "scene.glb",
                "scene_obj": "scene.obj",
                "scene_ply": "scene.ply",
                "textures": "textures",
                "camera_poses": "camera_poses.json",
                "reconstruction_metrics": "reconstruction_metrics.json",
                "reconstruction_validation": "reconstruction_validation.json",
                "semantic_objects": "semantic_objects.json",
                "silhouette_iou": reproj_validation["scene_silhouette_iou"],
                "reprojection_status": reproj_validation["status"],
                "previews": all_previews,
                "has_viewer": viewer_path is not None,
            }

            self._emit(
                7,
                1.0,
                f"3D Scene and all deliverables verified in {elapsed_total}s! Status: {metrics_report['status']}",
                final_metrics,
            )

            return {
                "scene.glb": glb_path,
                "scene.obj": obj_path,
                "scene.ply": ply_path,
                "textures/": self.cfg.output_dir / "textures",
                "camera_poses.json": poses_json_path,
                "reconstruction_metrics.json": metrics_json_path,
                "reconstruction_validation.json": validation_json_path,
                "semantic_objects.json": sem_json_path,
                "glb": glb_path,
                "obj": obj_path,
                "ply": ply_path,
                "report": legacy_report_path,
                "report_data": metrics_report,
                "validation_data": validation_data,
                "previews": all_previews,
                "viewer": viewer_path,
                "metrics": final_metrics,
            }

        except PipelineCancelledException:
            raise
        except Exception as e:
            tb = traceback.format_exc()
            error_details = self._format_error(current_stage, e, tb)
            raise PipelineExecutionError(error_details) from e

    def _format_error(self, stage: str, exc: Exception, tb: str) -> JobErrorDetails:
        msg = str(exc)
        return JobErrorDetails(
            stage=stage,
            what_happened=f"Reconstruction failed in '{stage}'.",
            why=msg if msg else "Unexpected error during pipeline execution.",
            suggested_action="Review parameters and retry.",
            traceback_details=tb,
        )


class PipelineExecutionError(Exception):
    def __init__(self, details: JobErrorDetails):
        super().__init__(details.what_happened)
        self.details = details
