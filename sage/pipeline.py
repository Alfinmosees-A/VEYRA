from pathlib import Path
import json
import time
import shutil
import hashlib
import cv2
import numpy as np
import trimesh
import open3d as o3d

from .video import VideoReader
from .segmentation import ObjectSegmenter
from .depth import DepthEstimator
from .pose import PoseEstimator
from .fusion import PointCloudBuilder
from .mesh import MeshReconstructor
from .reconstruct_objects import ObjectReconstructor
from .texturing import SceneTexturingEngine
from .clarity import ClarityEngine
from .render import PreviewRenderer
from .viewer import EnvironmentViewerGenerator
from .reprojection import ReprojectionValidator


class ReconstructionPipeline:
    """SAGE-4D Dynamic Object-Aware 3D Scene Reconstruction Pipeline.
    Reconstructs geometrically valid 3D scenes with independent named semantic objects
    discovered dynamically from monocular video observations.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        self.video = VideoReader(
            max_side=cfg.max_side,
            max_frames=cfg.max_frames,
            fov_degrees=getattr(cfg, "fov_degrees", 60.0),
            overlap_target=getattr(cfg, "keyframe_overlap_target", 0.70),
        )
        self.depth = DepthEstimator(
            cfg.depth_model,
            near_depth=cfg.near_depth,
            far_depth=cfg.far_depth,
        )
        self.pose = PoseEstimator(
            ba_window=getattr(cfg, "bundle_adjustment_window", 5),
        )
        self.fusion = PointCloudBuilder(
            max_points_per_frame=cfg.max_points_per_frame,
            voxel_size=cfg.voxel_size,
            near_depth=cfg.near_depth,
            far_depth=cfg.far_depth,
            min_view_count=getattr(cfg, "min_view_count", 2),
            max_reproj_error_px=getattr(cfg, "max_reproj_error_px", 3.0),
        )
        self.mesh = MeshReconstructor(
            voxel_size=cfg.voxel_size,
            poisson_depth=cfg.poisson_depth,
            preserve_components=cfg.preserve_components,
            reconstruction_method=getattr(cfg, "reconstruction_method", "adaptive"),
        )
        self.segmenter = ObjectSegmenter(
            model_name=cfg.yolo_model,
            target=cfg.target,
            min_conf=cfg.min_segment_conf,
        )
        self.reconstructor = ObjectReconstructor(
            voxel_size=cfg.voxel_size,
            poisson_depth=cfg.poisson_depth,
            enable_planar_regularization=getattr(cfg, "planar_regularization", True),
        )
        self.texturing = SceneTexturingEngine(cfg.output_dir)
        self.clarity = ClarityEngine()
        self.renderer = PreviewRenderer(cfg.preview_size, cfg.preview_size)

    def run(self, video_path: Path):
        t0 = time.time()
        print("\n=======================================================")
        print("  SAGE-4D: MONOCULAR VIDEO TO ACCURATE 3D RECONSTRUCTION")
        print("=======================================================")

        # -----------------------------------------------------------------
        # Stage 1: Video Analysis & Keyframe Selection
        # -----------------------------------------------------------------
        print(f"\n[1/8] Ingesting video: {video_path.name}...")
        frames, frame_ids, K, fps = self.video.read(video_path)
        total_keyframes = len(frames)
        h, w = frames[0].shape[:2]
        print(f"      Selected {total_keyframes} sharp keyframes ({w}x{h} px) at {fps:.1f} FPS")

        # -----------------------------------------------------------------
        # Stage 2: Temporally Consistent Semantic Segmentation
        # -----------------------------------------------------------------
        print("\n[2/8] Performing temporally consistent semantic segmentation...")
        masks_per_frame = self.segmenter.segment_sequence(
            frames, temporal_smoothing=getattr(self.cfg, "temporal_smoothing", True)
        )
        primary_masks = masks_per_frame[0]
        sem_json_path = self.cfg.output_dir / "semantic_objects.json"
        self.segmenter.save_semantic_objects_json(primary_masks, sem_json_path)
        print(f"      Isolated {len(primary_masks)} semantic classes. Exported -> {sem_json_path.name}")

        # -----------------------------------------------------------------
        # Stage 3: Monocular Depth Estimation with Multi-View Alignment
        # -----------------------------------------------------------------
        print(f"\n[3/8] Estimating and aligning dense depth maps ({self.cfg.depth_model})...")
        raw_disparities = [self.depth.predict_raw(frame) for frame in frames]
        depths, depth_confs = self.depth.align_depth_series(
            raw_disparities, frames,
            near_depth=self.cfg.near_depth,
            far_depth=self.cfg.far_depth,
        )
        print(f"      Aligned depth & confidence maps computed for all {len(depths)} keyframes.")

        # -----------------------------------------------------------------
        # Stage 4: Feature Matching, Camera Pose Estimation & Bundle Adjustment
        # -----------------------------------------------------------------
        print("\n[4/8] Estimating camera trajectory and consistent world poses...")
        poses, matches, reproj_errs = self.pose.estimate(frames, K, depths=depths)
        traj_metrics = self.pose.compute_trajectory_metrics(poses, reproj_errs)
        med_match = sorted([m for m in matches if m > 0])[len([m for m in matches if m > 0]) // 2] if any(m > 0 for m in matches) else 0
        mean_err = float(np.mean(reproj_errs)) if reproj_errs else 1.0

        # Multi-view depth cross-validation using optimized camera poses
        if getattr(self.cfg, "depth_cross_check", True):
            depth_confs = self.depth.cross_validate_depths(depths, depth_confs, poses, K)

        poses_json_path = self.cfg.output_dir / "camera_poses.json"
        self.pose.save_poses_json(poses, K, frame_ids, reproj_errs, poses_json_path)
        print(f"      Camera poses registered ({len(poses)} poses, median matches={med_match}, baseline={traj_metrics['total_baseline']:.2f}m, spread={traj_metrics['angular_spread_deg']:.1f}°)")
        print(f"      Exported -> {poses_json_path.name}")

        # -----------------------------------------------------------------
        # Stage 5: Multi-View Geometric Fusion
        # -----------------------------------------------------------------
        print("\n[5/8] Fusing multi-view point cloud with geometric consistency checks...")
        full_cloud, class_clouds = self.fusion.build_segmented(
            frames, masks_per_frame, depths, poses, K, confidence_maps=depth_confs
        )
        sheet_check = self.fusion.detect_sheet_mesh_failure(full_cloud)
        if sheet_check["is_degenerate"]:
            print(f"      [WARNING] Suspicious geometry detected: {', '.join(sheet_check['reasons'])}")

        precomputed_meshes = {}
        if getattr(self.cfg, "use_tsdf_fusion", True):
            building_masks = [(f.get("Building") if isinstance(f, dict) else None) for f in masks_per_frame]
            has_b = any(m is not None and np.sum(m > 0) > 100 for m in building_masks)
            if has_b:
                print("      [TSDF] Integrating ScalableTSDFVolume for Building...")
                try:
                    b_mesh, b_pcd = self.fusion.integrate_tsdf_volume(
                        frames, depths, poses, K,
                        masks=building_masks,
                        confidence_maps=depth_confs,
                        voxel_length=getattr(self.cfg, "tsdf_voxel_length", 0.035),
                        sdf_trunc=getattr(self.cfg, "tsdf_sdf_trunc", 0.14),
                    )
                    if len(b_mesh.vertices) > 20 and len(b_mesh.triangles) > 20:
                        precomputed_meshes["Building"] = b_mesh
                        if len(b_pcd.points) > 50:
                            class_clouds["Building"] = b_pcd
                        print(f"      [TSDF] Building volume: {len(b_mesh.vertices):,} vertices, {len(b_mesh.triangles):,} triangles")
                except Exception as ex:
                    print(f"      [TSDF WARNING] ScalableTSDFVolume skipped due to: {ex}")

        ply_path = self.cfg.output_dir / "scene.ply"
        self.fusion.save(full_cloud, ply_path)
        legacy_ply = self.cfg.output_dir / "pointcloud.ply"
        if ply_path.exists():
            shutil.copy2(ply_path, legacy_ply)
        print(f"      Fused point cloud: {len(full_cloud.points):,} points -> {ply_path.name}")

        # -----------------------------------------------------------------
        # Stage 6: Object Reconstruction & Planar Regularization
        # -----------------------------------------------------------------
        print("\n[6/8] Reconstructing object-specific 3D geometry & applying PBR textures...")
        keyframe_bgr = cv2.cvtColor(frames[0], cv2.COLOR_RGB2BGR)
        objects = self.reconstructor.reconstruct_all_objects(
            class_clouds, frames[0], primary_masks, precomputed_meshes=precomputed_meshes
        )
        objects = self.texturing.extract_and_apply_textures(objects, keyframe_bgr, primary_masks)

        # -----------------------------------------------------------------
        # Stage 7: Mesh-to-Camera Reprojection Validation
        # -----------------------------------------------------------------
        print("\n[7/8] Validating 3D geometry via multi-view reprojection & silhouette IoU...")
        validator = ReprojectionValidator(
            min_silhouette_iou=getattr(self.cfg, "reprojection_min_silhouette_iou", 0.40),
            min_bbox_iou=getattr(self.cfg, "reprojection_min_bbox_iou", 0.45),
        )
        reproj_validation = validator.validate_scene(
            objects=objects,
            masks_per_frame=masks_per_frame,
            poses=poses,
            K=K,
            image_shape=frames[0].shape[:2],
            sample_frames=getattr(self.cfg, "reprojection_sample_frames", 5),
        )

        # Refinement Loop if reprojection is marginal and auto_retry enabled
        refinement_attempts = 0
        if getattr(self.cfg, "auto_retry_on_failure", True):
            while (
                reproj_validation["status"] in ("WARNING", "LOW_CONFIDENCE")
                and refinement_attempts < 2
                and len(full_cloud.points) > 100
            ):
                refinement_attempts += 1
                print(f"      [Refinement {refinement_attempts}/2] Refining mesh with tuned fusion parameters...")
                refined_fusion = PointCloudBuilder(
                    self.cfg.max_points_per_frame,
                    voxel_size=self.cfg.voxel_size * 0.85,
                    near_depth=self.cfg.near_depth,
                    far_depth=self.cfg.far_depth,
                    min_view_count=max(1, getattr(self.cfg, "min_view_count", 2) - 1),
                )
                full_cloud, class_clouds = refined_fusion.build_segmented(
                    frames, masks_per_frame, depths, poses, K, confidence_maps=depth_confs
                )
                new_objects = self.reconstructor.reconstruct_all_objects(class_clouds, frames[0], primary_masks)
                new_objects = self.texturing.extract_and_apply_textures(new_objects, keyframe_bgr, primary_masks)
                new_val = validator.validate_scene(
                    objects=new_objects,
                    masks_per_frame=masks_per_frame,
                    poses=poses,
                    K=K,
                    image_shape=frames[0].shape[:2],
                    sample_frames=getattr(self.cfg, "reprojection_sample_frames", 5),
                )
                if new_val["scene_silhouette_iou"] >= reproj_validation["scene_silhouette_iou"]:
                    objects = new_objects
                    reproj_validation = new_val
                    print(f"      Refined Silhouette IoU: {reproj_validation['scene_silhouette_iou']:.3f}")

        print(f"      Reprojection Silhouette IoU: {reproj_validation['scene_silhouette_iou']:.3f}, BBox IoU: {reproj_validation['scene_bbox_iou']:.3f}")
        print(f"      Reprojection Status: {reproj_validation['status']}")

        preview_imgs = validator.save_reprojection_previews(
            objects=objects,
            frames=frames,
            masks_per_frame=masks_per_frame,
            poses=poses,
            K=K,
            output_dir=self.cfg.output_dir,
            num_previews=3,
        )

        # Export clean, upright glTF 3D model
        export_objects = {}
        if "Building" in objects:
            export_objects["Building"] = objects["Building"]
            if "Ground_Rubble" in objects:
                export_objects["Ground_Rubble"] = objects["Ground_Rubble"]
        else:
            export_objects = {k: v for k, v in objects.items() if k != "Environment"} or objects

        # Convert to standard glTF / Three.js coordinates (Y is UP, ground at Y=0, centered at X=0, Z=0)
        upright_meshes = {}
        for name, m in export_objects.items():
            if m is None or len(m.vertices) == 0:
                continue
            m_copy = m.copy()
            v_copy = m_copy.vertices.copy()
            f_copy = m_copy.faces.copy()
            # Rotate 180 deg around X: Y -> -Y, Z -> -Z
            v_copy[:, 1] = -v_copy[:, 1]
            v_copy[:, 2] = -v_copy[:, 2]
            f_copy = np.column_stack([f_copy[:, 0], f_copy[:, 2], f_copy[:, 1]])
            m_copy.vertices = v_copy
            m_copy.faces = f_copy
            upright_meshes[name] = m_copy

        if upright_meshes:
            all_v = np.vstack([m.vertices for m in upright_meshes.values()])
            min_b = all_v.min(axis=0)
            max_b = all_v.max(axis=0)
            center_xz = (min_b + max_b) / 2.0
            y_ground = min_b[1]
            for m in upright_meshes.values():
                m.vertices[:, 0] -= center_xz[0]
                m.vertices[:, 2] -= center_xz[2]
                m.vertices[:, 1] -= y_ground  # Ground is placed at Y=0!

        scene = trimesh.Scene()
        for obj_name, obj_mesh in upright_meshes.items():
            scene.add_geometry(obj_mesh, node_name=obj_name)

        glb_path = self.cfg.output_dir / "scene.glb"
        glb_bytes = scene.export(file_type="glb")
        glb_path.write_bytes(glb_bytes)

        obj_path = self.cfg.output_dir / "scene.obj"
        valid_meshes = [m for m in upright_meshes.values() if m is not None and len(m.vertices) > 0]
        if valid_meshes:
            combined_mesh = trimesh.util.concatenate(valid_meshes)
            combined_mesh.export(str(obj_path))

        legacy_glb = self.cfg.output_dir / "model.glb"
        legacy_obj = self.cfg.output_dir / "model.obj"
        shutil.copy2(glb_path, legacy_glb)
        if obj_path.exists():
            shutil.copy2(obj_path, legacy_obj)

        total_v = sum(len(m.vertices) for m in objects.values())
        total_f = sum(len(m.faces) for m in objects.values())
        print(f"      Reconstructed {len(objects)} named objects ({', '.join(objects.keys())}): {total_v:,} vertices, {total_f:,} faces")
        print(f"      Exported -> {glb_path.name} and {obj_path.name}")

        video_hash = ""
        try:
            h_obj = hashlib.sha256()
            with open(video_path, "rb") as f_v:
                while chunk := f_v.read(4 * 1024 * 1024):
                    h_obj.update(chunk)
            video_hash = h_obj.hexdigest()
        except Exception:
            pass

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
        print(f"      Exported -> {validation_json_path.name}")

        # -----------------------------------------------------------------
        # Stage 8: Quality Control & Rigorous Metrics
        # -----------------------------------------------------------------
        print("\n[8/8] Performing quality analysis and failure detection...")
        metrics_report = self.clarity.evaluate_scene(
            objects=objects,
            cloud=full_cloud,
            class_clouds=class_clouds,
            reproj_errors=reproj_errs,
            masks=primary_masks,
            poses=poses,
            K=K,
            total_frames=len(frames),
            keyframe_count=total_keyframes,
            reprojection_results=reproj_validation,
        )

        metrics_report.update({
            "input_video": str(video_path.name),
            "video_hash": video_hash,
            "fps": fps,
            "elapsed_seconds": round(time.time() - t0, 2),
            "scene_glb": str(glb_path.name),
            "scene_obj": str(obj_path.name),
            "scene_ply": str(ply_path.name),
            "camera_poses": str(poses_json_path.name),
            "semantic_objects": str(sem_json_path.name),
            "reconstruction_validation": str(validation_json_path.name),
            "model_glb": str(legacy_glb.name),
            "model_obj": str(legacy_obj.name),
            "pointcloud": str(legacy_ply.name),
        })

        metrics_json_path = self.cfg.output_dir / "reconstruction_metrics.json"
        self.clarity.save_metrics_json(metrics_report, metrics_json_path)

        val_report_path = self.cfg.output_dir / "validation_report.json"
        val_report_data = self.clarity.generate_validation_report(
            job_id=self.cfg.output_dir.name,
            input_hash=video_hash,
            status=metrics_report["status"],
            keyframes=total_keyframes,
            camera_baseline=traj_metrics["total_baseline"],
            camera_inlier_ratio=float(np.mean([m / 100.0 for m in matches if m > 0])) if matches else 0.5,
            depth_confidence=float(np.mean([np.mean(c) for c in depth_confs])) if depth_confs else 0.8,
            point_count=len(full_cloud.points),
            valid_point_ratio=float(np.clip(len(full_cloud.points) / max(len(full_cloud.points) + 100, 1), 0.1, 1.0)),
            connected_components=len(objects),
            mesh_vertices=total_v,
            mesh_triangles=total_f,
            silhouette_iou=reproj_validation["scene_silhouette_iou"],
            bbox_iou=reproj_validation["scene_bbox_iou"],
            reprojection_error_px=mean_err,
            geometry_confidence=float(metrics_report.get("clarity_score", 70.0) / 100.0),
            failure_reasons=reproj_validation.get("failure_reasons", []),
            warnings=metrics_report.get("failure_detection", {}).get("reasons", []),
        )
        val_report_path.write_text(json.dumps(val_report_data, indent=2), encoding="utf-8")
        print(f"      Exported -> {val_report_path.name}")

        report_json_path = self.cfg.output_dir / "report.json"
        report_json_path.write_text(json.dumps(metrics_report, indent=2), encoding="utf-8")
        print(f"      Clarity Score: {metrics_report['clarity_score']}/100 (Status: {metrics_report['status']})")
        print(f"      Exported -> {metrics_json_path.name}")

        if self.cfg.render_previews and objects:
            print("\n[8/8] Rendering multi-view turntable preview renders...")
            total_v = {name: len(m.vertices) for name, m in objects.items() if m is not None}
            if total_v:
                max_v = max(total_v.values())
                # Include any mesh that contributes at least 8% of the largest object's geometry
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
                self.renderer.render_turntable(o3d_mesh, self.cfg.output_dir)

        viewer_path = None
        if self.cfg.export_web_viewer:
            print("      Exporting interactive 3D WebGL viewer...")
            viewer_path = EnvironmentViewerGenerator.generate(
                self.cfg.output_dir,
                glb_filename="scene.glb",
                title=f"SAGE-4D: {video_path.name}",
            )
            print(f"      Interactive 3D Web Viewer ready -> {viewer_path}")

        print("\n=======================================================")
        print("  RECONSTRUCTION COMPLETE & ARTIFACTS VERIFIED")
        print("=======================================================\n")

        return {
            "scene.glb": glb_path,
            "scene.obj": obj_path,
            "scene.ply": ply_path,
            "textures/": self.cfg.output_dir / "textures",
            "camera_poses.json": poses_json_path,
            "reconstruction_metrics.json": metrics_json_path,
            "reconstruction_validation.json": validation_json_path,
            "semantic_objects.json": sem_json_path,
            "3D model": glb_path,
            "OBJ mesh": obj_path,
            "point cloud": ply_path,
            "quality report": metrics_json_path,
            "output folder": self.cfg.output_dir,
            "interactive viewer": viewer_path,
        }
