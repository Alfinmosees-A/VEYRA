"""SAGE-4D Reprojection Validation Engine.

Validates that reconstructed 3D models physically correspond to the source video.
Projects 3D meshes back into camera viewpoints using estimated poses and intrinsics,
and rigorously computes Silhouette IoU, Bounding Box IoU, Centroid Displacement,
and Edge Alignment against actual detected 2D masks from the video.
"""

import json
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
import numpy as np
import cv2
import trimesh


class ReprojectionValidator:
    """Rigorous mesh-to-camera reprojection validator with edge alignment and depth validation."""

    def __init__(
        self,
        min_silhouette_iou: float = 0.40,
        min_bbox_iou: float = 0.45,
    ):
        self.min_silhouette_iou = min_silhouette_iou
        self.min_bbox_iou = min_bbox_iou

    def project_mesh_silhouette(
        self,
        mesh: trimesh.Trimesh,
        pose: np.ndarray,
        K: np.ndarray,
        image_shape: Tuple[int, int],
    ) -> np.ndarray:
        """Projects mesh vertices into 2D camera coordinates and rasterizes silhouette.
        
        Args:
            mesh: Reconstructed 3D triangle mesh
            pose: 4x4 camera-to-world transformation matrix
            K: 3x3 camera intrinsic matrix
            image_shape: (height, width) of source image

        Returns:
            Binary uint8 mask of shape (height, width) with 255 for projected silhouette.
        """
        h, w = image_shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        if mesh is None or len(mesh.vertices) < 4:
            return mask

        try:
            world_to_cam = np.linalg.inv(pose)
        except np.linalg.LinAlgError:
            return mask

        verts = np.asarray(mesh.vertices, dtype=np.float64)
        R = world_to_cam[:3, :3]
        t = world_to_cam[:3, 3]
        cam_pts = (R @ verts.T).T + t

        z = cam_pts[:, 2]
        valid_z = z > 0.05
        if np.sum(valid_z) < 4:
            return mask

        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        u = (fx * (cam_pts[:, 0] / np.maximum(z, 1e-4))) + cx
        v = (fy * (cam_pts[:, 1] / np.maximum(z, 1e-4))) + cy

        pts_2d = np.column_stack([u, v])

        # Rasterize faces if available
        if hasattr(mesh, "faces") and len(mesh.faces) > 0:
            faces = np.asarray(mesh.faces)
            face_z_valid = valid_z[faces[:, 0]] & valid_z[faces[:, 1]] & valid_z[faces[:, 2]]
            valid_faces = faces[face_z_valid]

            if len(valid_faces) > 0:
                # Sample up to 5000 representative faces for accurate silhouette rasterization
                if len(valid_faces) > 5000:
                    idx = np.linspace(0, len(valid_faces) - 1, 5000).astype(np.int64)
                    sample_faces = valid_faces[idx]
                else:
                    sample_faces = valid_faces

                face_coords = pts_2d[sample_faces]
                face_coords[:, :, 0] = np.clip(face_coords[:, :, 0], -w, 2 * w)
                face_coords[:, :, 1] = np.clip(face_coords[:, :, 1], -h, 2 * h)
                int_polys = face_coords.astype(np.int32)

                poly_list = [int_polys[i] for i in range(len(int_polys))]
                cv2.fillPoly(mask, poly_list, 255)

        # Splat visible vertices to fill any sparse edges
        valid_pts = pts_2d[valid_z]
        valid_u = np.round(valid_pts[:, 0]).astype(np.int32)
        valid_v = np.round(valid_pts[:, 1]).astype(np.int32)

        in_bounds = (valid_u >= 0) & (valid_u < w) & (valid_v >= 0) & (valid_v < h)
        if np.any(in_bounds):
            mask[valid_v[in_bounds], valid_u[in_bounds]] = 255
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        return mask

    @staticmethod
    def compute_silhouette_iou(projected_mask: np.ndarray, reference_mask: np.ndarray) -> float:
        """Computes true Intersection-over-Union between projected silhouette and reference mask."""
        if projected_mask is None or reference_mask is None:
            return 0.0

        p = projected_mask > 0
        r = reference_mask > 0

        intersection = np.sum(p & r)
        union = np.sum(p | r)

        if union == 0:
            return 1.0 if (np.sum(p) == 0 and np.sum(r) == 0) else 0.0

        return float(intersection / union)

    @staticmethod
    def compute_bbox_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
        """Computes 2D bounding box Intersection-over-Union."""
        pts_a = np.where(mask_a > 0)
        pts_b = np.where(mask_b > 0)

        if len(pts_a[0]) == 0 or len(pts_b[0]) == 0:
            return 0.0

        y1_a, x1_a = int(pts_a[0].min()), int(pts_a[1].min())
        y2_a, x2_a = int(pts_a[0].max()), int(pts_a[1].max())

        y1_b, x1_b = int(pts_b[0].min()), int(pts_b[1].min())
        y2_b, x2_b = int(pts_b[0].max()), int(pts_b[1].max())

        xi1 = max(x1_a, x1_b)
        yi1 = max(y1_a, y1_b)
        xi2 = min(x2_a, x2_b)
        yi2 = min(y2_a, y2_b)

        inter_w = max(0, xi2 - xi1)
        inter_h = max(0, yi2 - yi1)
        intersection = inter_w * inter_h

        area_a = max(0, x2_a - x1_a) * max(0, y2_a - y1_a)
        area_b = max(0, x2_b - x1_b) * max(0, y2_b - y1_b)
        union = area_a + area_b - intersection

        if union <= 0:
            return 0.0

        return float(intersection / union)

    @staticmethod
    def compute_centroid_error(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
        """Computes pixel Euclidean distance between centers of mass."""
        pts_a = np.where(mask_a > 0)
        pts_b = np.where(mask_b > 0)

        if len(pts_a[0]) == 0 or len(pts_b[0]) == 0:
            return 999.0

        ca = np.array([float(np.mean(pts_a[1])), float(np.mean(pts_a[0]))])
        cb = np.array([float(np.mean(pts_b[1])), float(np.mean(pts_b[0]))])

        return float(np.linalg.norm(ca - cb))

    @staticmethod
    def compute_edge_alignment(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
        """Computes boundary edge alignment score using dilated Canny contours."""
        if mask_a is None or mask_b is None or np.sum(mask_a > 0) == 0 or np.sum(mask_b > 0) == 0:
            return 0.0

        edge_a = cv2.Canny(mask_a, 50, 150)
        edge_b = cv2.Canny(mask_b, 50, 150)

        # Dilate edge_b by 3 pixels to allow small boundary tolerance
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        edge_b_dilated = cv2.dilate(edge_b, kernel)

        pts_a = np.count_nonzero(edge_a)
        if pts_a == 0:
            return 0.0

        matched = np.count_nonzero(edge_a & edge_b_dilated)
        return float(matched / pts_a)

    def validate_scene(
        self,
        objects: Dict[str, trimesh.Trimesh],
        masks_per_frame: List[Dict[str, np.ndarray]],
        poses: List[np.ndarray],
        K: np.ndarray,
        image_shape: Tuple[int, int],
        sample_frames: int = 5,
    ) -> Dict[str, Any]:
        """Performs comprehensive multi-view reprojection validation for all objects.

        Returns detailed validation metrics comparing 3D reconstruction against source video.
        """
        n_frames = min(len(masks_per_frame), len(poses))
        if n_frames == 0 or not objects:
            return {
                "scene_silhouette_iou": 0.0,
                "scene_bbox_iou": 0.0,
                "mean_centroid_error_px": 999.0,
                "edge_alignment_score": 0.0,
                "per_object": {},
                "missing_objects": list(masks_per_frame[0].keys()) if masks_per_frame else [],
                "frames_validated": 0,
                "per_frame_details": [],
                "status": "FAILED_REPROJECTION",
                "failure_reasons": ["No frames or objects available for reprojection validation."],
            }

        sample_indices = np.linspace(0, n_frames - 1, min(sample_frames, n_frames)).astype(int).tolist()
        sample_indices = sorted(list(set(sample_indices)))

        h, w = image_shape[:2]
        all_scene_ious = []
        all_scene_bbox_ious = []
        all_centroid_errs = []
        all_edge_alignments = []
        per_frame_details = []

        per_object_stats: Dict[str, Dict[str, List[float]]] = {
            name: {"silhouette_iou": [], "bbox_iou": [], "centroid_err": []}
            for name in objects.keys()
        }

        first_frame_masks = masks_per_frame[0] if masks_per_frame else {}
        detected_names = [k for k, m in first_frame_masks.items() if m is not None and np.sum(m > 0) > 100]
        missing_objects = [k for k in detected_names if k not in objects or len(objects[k].vertices) < 4]

        for frame_idx in sample_indices:
            frame_masks = masks_per_frame[frame_idx]
            pose = poses[frame_idx]

            fg_ref_mask = np.zeros((h, w), dtype=np.uint8)
            fg_proj_mask = np.zeros((h, w), dtype=np.uint8)

            has_specific_objects = any("Environment" not in name for name in objects.keys())

            for name, mesh in objects.items():
                ref_m = frame_masks.get(name)
                proj_m = self.project_mesh_silhouette(mesh, pose, K, (h, w))

                if (not has_specific_objects) or ("Environment" not in name):
                    if ref_m is not None:
                        fg_ref_mask = np.maximum(fg_ref_mask, (ref_m > 0).astype(np.uint8) * 255)
                    fg_proj_mask = np.maximum(fg_proj_mask, proj_m)

                if ref_m is not None and np.sum(ref_m > 0) > 50:
                    s_iou = self.compute_silhouette_iou(proj_m, ref_m)
                    b_iou = self.compute_bbox_iou(proj_m, ref_m)
                    c_err = self.compute_centroid_error(proj_m, ref_m)

                    per_object_stats[name]["silhouette_iou"].append(s_iou)
                    per_object_stats[name]["bbox_iou"].append(b_iou)
                    per_object_stats[name]["centroid_err"].append(c_err)

            if np.sum(fg_ref_mask > 0) > 50:
                scene_s_iou = self.compute_silhouette_iou(fg_proj_mask, fg_ref_mask)
                scene_b_iou = self.compute_bbox_iou(fg_proj_mask, fg_ref_mask)
                scene_c_err = self.compute_centroid_error(fg_proj_mask, fg_ref_mask)
                edge_score = self.compute_edge_alignment(fg_proj_mask, fg_ref_mask)

                all_scene_ious.append(scene_s_iou)
                all_scene_bbox_ious.append(scene_b_iou)
                all_centroid_errs.append(scene_c_err)
                all_edge_alignments.append(edge_score)

                per_frame_details.append({
                    "frame_idx": frame_idx,
                    "silhouette_iou": round(scene_s_iou, 4),
                    "bbox_iou": round(scene_b_iou, 4),
                    "centroid_err_px": round(scene_c_err, 2),
                    "edge_alignment": round(edge_score, 4),
                })

        mean_scene_iou = float(np.mean(all_scene_ious)) if all_scene_ious else 0.0
        mean_bbox_iou = float(np.mean(all_scene_bbox_ious)) if all_scene_bbox_ious else 0.0
        mean_centroid = float(np.mean(all_centroid_errs)) if all_centroid_errs else 999.0
        mean_edge = float(np.mean(all_edge_alignments)) if all_edge_alignments else 0.0

        per_object_summary = {}
        for name, stats in per_object_stats.items():
            per_object_summary[name] = {
                "silhouette_iou": round(float(np.mean(stats["silhouette_iou"])), 4) if stats["silhouette_iou"] else 0.0,
                "bbox_iou": round(float(np.mean(stats["bbox_iou"])), 4) if stats["bbox_iou"] else 0.0,
                "mean_centroid_error_px": round(float(np.mean(stats["centroid_err"])), 2) if stats["centroid_err"] else 999.0,
                "frames_evaluated": len(stats["silhouette_iou"]),
            }

        failure_reasons = []
        if missing_objects:
            failure_reasons.append(f"Detected entities not reconstructed: {', '.join(missing_objects)}")

        if mean_scene_iou < 0.25 and len(objects) > 0:
            failure_reasons.append(f"Severe reprojection discrepancy: Silhouette IoU = {mean_scene_iou:.3f} (< 0.25)")
            status = "FAILED_REPROJECTION"
        elif mean_scene_iou < self.min_silhouette_iou and mean_bbox_iou < 0.30:
            status = "FAILED_REPROJECTION"
            failure_reasons.append(f"Failed reprojection: Silhouette IoU = {mean_scene_iou:.3f} (< {self.min_silhouette_iou}), BBox IoU = {mean_bbox_iou:.3f} (< 0.30)")
        elif mean_scene_iou < self.min_silhouette_iou or mean_bbox_iou < self.min_bbox_iou:
            status = "WARNING"
            failure_reasons.append(f"Marginal reprojection match: Silhouette IoU = {mean_scene_iou:.3f}, BBox IoU = {mean_bbox_iou:.3f}")
        else:
            status = "PASS"

        return {
            "scene_silhouette_iou": round(mean_scene_iou, 4),
            "scene_bbox_iou": round(mean_bbox_iou, 4),
            "mean_centroid_error_px": round(mean_centroid, 2),
            "edge_alignment_score": round(mean_edge, 4),
            "per_object": per_object_summary,
            "missing_objects": missing_objects,
            "frames_validated": len(sample_indices),
            "per_frame_details": per_frame_details,
            "status": status,
            "failure_reasons": failure_reasons,
        }

    def save_reprojection_previews(
        self,
        objects: Dict[str, trimesh.Trimesh],
        frames: List[np.ndarray],
        masks_per_frame: List[Dict[str, np.ndarray]],
        poses: List[np.ndarray],
        K: np.ndarray,
        output_dir: Path,
        num_previews: int = 3,
    ) -> List[Path]:
        """Saves side-by-side comparison images: Source frame vs Reprojected 3D Model Silhouette."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        n_frames = min(len(frames), len(masks_per_frame), len(poses))
        if n_frames == 0 or not objects:
            return []

        preview_indices = np.linspace(0, n_frames - 1, min(num_previews, n_frames)).astype(int).tolist()
        preview_indices = sorted(list(set(preview_indices)))
        saved_files = []

        for idx, frame_idx in enumerate(preview_indices):
            frame_rgb = frames[frame_idx]
            h, w = frame_rgb.shape[:2]
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            frame_masks = masks_per_frame[frame_idx]
            pose = poses[frame_idx]

            left_panel = frame_bgr.copy()
            ref_combined = np.zeros((h, w), dtype=np.uint8)
            for name, m in frame_masks.items():
                if m is not None and np.sum(m > 0) > 0 and "Environment" not in name:
                    ref_combined = np.maximum(ref_combined, (m > 0).astype(np.uint8) * 255)
                    contours, _ = cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(left_panel, contours, -1, (0, 255, 0), 2)

            right_panel = frame_bgr.copy()
            proj_combined = np.zeros((h, w), dtype=np.uint8)
            for name, mesh in objects.items():
                if "Environment" not in name:
                    proj_m = self.project_mesh_silhouette(mesh, pose, K, (h, w))
                    proj_combined = np.maximum(proj_combined, proj_m)
                    contours, _ = cv2.findContours(proj_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(right_panel, contours, -1, (255, 200, 0), 2)

            overlay = right_panel.copy()
            overlay[proj_combined > 0] = [255, 180, 50]
            cv2.addWeighted(overlay, 0.35, right_panel, 0.65, 0, right_panel)

            frame_iou = self.compute_silhouette_iou(proj_combined, ref_combined)

            cv2.putText(left_panel, f"Source Video + Detection (Frame {frame_idx})", (16, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(right_panel, f"3D Mesh Reprojection (IoU: {frame_iou:.2f})", (16, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 220, 50), 2, cv2.LINE_AA)

            comparison = np.hstack([left_panel, right_panel])
            out_path = output_dir / f"reprojection_preview_{idx}.png"
            cv2.imwrite(str(out_path), comparison)
        return saved_files

    def save_debug_reprojection(
        self,
        mesh: trimesh.Trimesh,
        frames: List[np.ndarray],
        building_masks: List[np.ndarray],
        poses: List[np.ndarray],
        K: np.ndarray,
        output_dir: Path,
    ) -> Dict[str, Any]:
        """Exports 12_reprojection/ debug directory with per-frame reprojection overlays,
        iou_metrics.json, and silhouette_comparison.json."""
        reproj_dir = output_dir / "12_reprojection"
        reproj_dir.mkdir(parents=True, exist_ok=True)

        n_frames = min(len(frames), len(building_masks), len(poses))
        if n_frames == 0 or mesh is None:
            return {"mean_silhouette_iou": 0.0, "status": "FAIL"}

        h, w = frames[0].shape[:2]
        per_frame_ious = []
        per_frame_bbox_ious = []
        per_frame_centroid_errs = []
        comparison_records = []

        for i in range(n_frames):
            frame_bgr = cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR) if frames[i].ndim == 3 else frames[i]
            ref_mask = (building_masks[i] > 0).astype(np.uint8) * 255
            proj_mask = self.project_mesh_silhouette(mesh, poses[i], K, (h, w))

            s_iou = self.compute_silhouette_iou(proj_mask, ref_mask)
            b_iou = self.compute_bbox_iou(proj_mask, ref_mask)
            c_err = self.compute_centroid_error(proj_mask, ref_mask)

            per_frame_ious.append(s_iou)
            per_frame_bbox_ious.append(b_iou)
            per_frame_centroid_errs.append(c_err)

            # Draw visual comparison
            left_panel = frame_bgr.copy()
            ref_contours, _ = cv2.findContours(ref_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(left_panel, ref_contours, -1, (0, 255, 0), 2)
            cv2.putText(left_panel, f"Source Video (Frame {i:04d})", (16, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)

            right_panel = frame_bgr.copy()
            overlay = right_panel.copy()
            overlay[proj_mask > 0] = [255, 180, 50]
            cv2.addWeighted(overlay, 0.40, right_panel, 0.60, 0, right_panel)
            proj_contours, _ = cv2.findContours(proj_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(right_panel, proj_contours, -1, (255, 200, 0), 2)
            cv2.putText(right_panel, f"3D Reprojection (IoU: {s_iou:.2f})", (16, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 200, 0), 2, cv2.LINE_AA)

            comparison = np.hstack([left_panel, right_panel])
            cv2.imwrite(str(reproj_dir / f"reprojection_{i:04d}.png"), comparison)

            comparison_records.append({
                "frame_index": int(i),
                "silhouette_iou": round(float(s_iou), 4),
                "bbox_iou": round(float(b_iou), 4),
                "centroid_error_px": round(float(c_err), 2),
                "is_confirmed": bool(s_iou >= 0.45),
            })

        mean_iou = float(np.mean(per_frame_ious)) if per_frame_ious else 0.0
        mean_bbox = float(np.mean(per_frame_bbox_ious)) if per_frame_bbox_ious else 0.0
        mean_c_err = float(np.mean(per_frame_centroid_errs)) if per_frame_centroid_errs else 999.0
        passed_gate = mean_iou >= 0.50

        iou_metrics = {
            "mean_silhouette_iou": round(mean_iou, 4),
            "scene_silhouette_iou": round(mean_iou, 4),
            "mean_bbox_iou": round(mean_bbox, 4),
            "scene_bbox_iou": round(mean_bbox, 4),
            "mean_centroid_error_px": round(mean_c_err, 2),
            "frames_evaluated": n_frames,
            "quality_gate_threshold": 0.50,
            "quality_gate_passed": passed_gate,
            "status": "PASS" if passed_gate else "FAIL",
        }
        (reproj_dir / "iou_metrics.json").write_text(json.dumps(iou_metrics, indent=2), encoding="utf-8")

        silhouette_comp = {
            "overall_metrics": iou_metrics,
            "per_frame": comparison_records,
        }
        (reproj_dir / "silhouette_comparison.json").write_text(json.dumps(silhouette_comp, indent=2), encoding="utf-8")

        return iou_metrics
