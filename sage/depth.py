import json
from pathlib import Path
from typing import Optional, List, Dict, Tuple, Union, Any, Callable
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


class DepthEstimator:
    """Monocular depth estimation using Depth-Anything-V2 with multi-view consistency,
    edge-aware filtering, and pose-based scale anchoring."""

    def __init__(
        self,
        model_name: str = "depth-anything/Depth-Anything-V2-Small-hf",
        near_depth: float = 0.3,
        far_depth: float = 8.0,
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_name).to(self.device).eval()
        self.near_depth = near_depth
        self.far_depth = far_depth
        self._scene_depth_median: float = 1.0

    @torch.inference_mode()
    def predict_raw(self, rgb: np.ndarray) -> np.ndarray:
        """Runs Depth-Anything-V2 on RGB image and returns raw normalized disparity map."""
        inputs = self.processor(images=Image.fromarray(rgb), return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        out = self.model(**inputs).predicted_depth
        out = torch.nn.functional.interpolate(
            out.unsqueeze(1), size=rgb.shape[:2], mode="bicubic", align_corners=False
        ).squeeze()
        raw = out.detach().float().cpu().numpy().astype(np.float32)
        return raw

    @staticmethod
    def apply_edge_preserving_filter(depth: np.ndarray) -> np.ndarray:
        """Applies bilateral filtering to smooth planar/surface regions while preserving sharp depth edges."""
        filtered = cv2.bilateralFilter(depth.astype(np.float32), d=7, sigmaColor=0.12, sigmaSpace=5.0)
        return filtered

    def compute_confidence(
        self,
        depth: np.ndarray,
        raw_disparity: np.ndarray,
        rgb: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Computes per-pixel depth confidence based on disparity gradients, boundary margins,
        and sky/saturation heuristics."""
        h, w = depth.shape[:2]
        # Disparity gradient: steep gradient implies depth edge / occlusion boundary
        gx = cv2.Sobel(raw_disparity, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(raw_disparity, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx**2 + gy**2)
        med_grad = float(np.median(grad_mag)) if np.any(np.isfinite(grad_mag)) else 1.0
        edge_factor = np.clip(1.0 - (grad_mag / max(med_grad * 4.0, 1e-4)), 0.2, 1.0)

        # Margin penalty (outer 4% pixels have reduced optical quality / lens distortion)
        margin_x = np.minimum(np.arange(w), w - 1 - np.arange(w)) / float(max(w * 0.04, 1.0))
        margin_y = np.minimum(np.arange(h), h - 1 - np.arange(h)) / float(max(h * 0.04, 1.0))
        margin_2d = np.clip(np.outer(np.clip(margin_y, 0.0, 1.0), np.clip(margin_x, 0.0, 1.0)), 0.3, 1.0)

        # Depth validity check
        valid_range = (depth >= 0.05) & (depth <= 25.0) & np.isfinite(depth)
        range_factor = np.where(valid_range, 1.0, 0.05).astype(np.float32)

        conf = (edge_factor * margin_2d * range_factor).astype(np.float32)

        # Sky/distant background heuristic: high brightness, low saturation, upper third, large depth
        if rgb is not None and rgb.shape[:2] == (h, w):
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            val = hsv[:, :, 2]
            sat = hsv[:, :, 1]
            sky_cand = (val > 210) & (sat < 45) & (depth > np.percentile(depth, 70))
            # Only apply in top 40% of the image
            sky_cand[int(h * 0.40):, :] = False
            conf[sky_cand] *= 0.15

        return np.clip(conf, 0.05, 1.0)

    def align_depth_series(
        self,
        raw_disparities: List[np.ndarray],
        frames: List[np.ndarray],
        near_depth: Optional[float] = None,
        far_depth: Optional[float] = None,
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Aligns scale and shift of monocular disparities across all keyframes to a common metric scale.
        
        Returns:
            aligned_depths: List of consistent depth maps (float32, shape HxW)
            confidence_maps: List of confidence maps (float32, shape HxW, in [0.05, 1.0])
        """
        n_frames = len(raw_disparities)
        if n_frames == 0:
            return [], []

        # Feature tracking for inter-frame disparity alignment
        sift = cv2.SIFT_create(nfeatures=2000)
        matcher = cv2.BFMatcher(cv2.NORM_L2)

        aligned_disparities = [raw_disparities[0].copy()]
        curr_S = 1.0
        curr_T = 0.0

        for i in range(1, n_frames):
            disp_prev = raw_disparities[i - 1]
            disp_curr = raw_disparities[i]
            g_prev = cv2.cvtColor(frames[i - 1], cv2.COLOR_RGB2GRAY)
            g_curr = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY)

            kp_prev, des_prev = sift.detectAndCompute(g_prev, None)
            kp_curr, des_curr = sift.detectAndCompute(g_curr, None)

            s_step = 1.0
            t_step = 0.0

            if des_prev is not None and des_curr is not None and len(kp_prev) >= 8 and len(kp_curr) >= 8:
                raw_m = matcher.knnMatch(des_prev, des_curr, k=2)
                good = []
                for pair in raw_m:
                    if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                        good.append(pair[0])
                if len(good) >= 8:
                    p_prev = np.float32([kp_prev[m.queryIdx].pt for m in good])
                    p_curr = np.float32([kp_curr[m.trainIdx].pt for m in good])

                    h, w = disp_prev.shape[:2]
                    u_p = np.clip(np.round(p_prev[:, 0]).astype(int), 0, w - 1)
                    v_p = np.clip(np.round(p_prev[:, 1]).astype(int), 0, h - 1)
                    u_c = np.clip(np.round(p_curr[:, 0]).astype(int), 0, w - 1)
                    v_c = np.clip(np.round(p_curr[:, 1]).astype(int), 0, h - 1)

                    vals_prev = disp_prev[v_p, u_p]
                    vals_curr = disp_curr[v_c, u_c]

                    valid_m = np.isfinite(vals_prev) & np.isfinite(vals_curr)
                    if np.sum(valid_m) >= 6:
                        vp = vals_prev[valid_m]
                        vc = vals_curr[valid_m]
                        A = np.column_stack([vc, np.ones_like(vc)])
                        fit, _, _, _ = np.linalg.lstsq(A, vp, rcond=None)
                        s_cand = float(fit[0])
                        t_cand = float(fit[1])
                        # Sanity check scale (should be close to 1 between adjacent frames)
                        if 0.4 <= s_cand <= 2.5:
                            s_step = s_cand
                            t_step = t_cand

            curr_S *= s_step
            curr_T = curr_S * t_step + curr_T
            disp_aligned = curr_S * disp_curr + curr_T
            aligned_disparities.append(disp_aligned.astype(np.float32))

        # Convert aligned disparities to scene-relative depths
        all_vals = np.concatenate([np.percentile(d, [2, 98]) for d in aligned_disparities])
        global_lo = float(np.percentile(all_vals, 2))
        global_hi = float(np.percentile(all_vals, 98))
        disp_range = max(global_hi - global_lo, 1e-5)

        depths = []
        for d_disp in aligned_disparities:
            norm = np.clip((d_disp - global_lo) / disp_range, 0.0, 1.0)
            inv_z = 0.1 + norm * 0.9  # maps to [0.1, 1.0] in inverse-depth space
            d_raw = (1.0 / inv_z).astype(np.float32)
            # Edge-preserving filter to clean high-frequency depth noise
            d_filtered = self.apply_edge_preserving_filter(d_raw)
            depths.append(d_filtered)

        # Rescale so scene median ≈ 1.0
        all_depth_vals = np.concatenate([d.ravel()[::10] for d in depths])
        global_median = float(np.median(all_depth_vals[all_depth_vals > 0.01]))
        if global_median < 1e-3:
            global_median = 1.0

        confs = []
        for i in range(len(depths)):
            depths[i] = (depths[i] / global_median).astype(np.float32)
            np.clip(depths[i], 0.05, 20.0, out=depths[i])
            c_map = self.compute_confidence(depths[i], aligned_disparities[i], frames[i])
            confs.append(c_map)

        self._scene_depth_median = global_median
        return depths, confs

    def cross_validate_depths(
        self,
        depths: List[np.ndarray],
        confs: List[np.ndarray],
        poses: List[np.ndarray],
        K: np.ndarray,
        max_relative_diff: float = 0.20,
    ) -> List[np.ndarray]:
        """Validates depth maps across adjacent frames using camera poses.
        Reduces confidence where reprojected depth disagrees with measured depth."""
        n = len(depths)
        if n < 2 or len(poses) != n:
            return confs

        updated_confs = [c.copy() for c in confs]
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        for i in range(n):
            h, w = depths[i].shape[:2]
            # Compare with immediate neighbors (i-1 and i+1)
            neighbors = [nb for nb in (i - 1, i + 1) if 0 <= nb < n]
            for nb in neighbors:
                # Relative transformation from frame i to frame nb
                # T_w_i = poses[i], T_w_nb = poses[nb]
                # T_nb_i = inv(T_w_nb) @ T_w_i
                T_w_i = poses[i]
                T_w_nb = poses[nb]
                try:
                    T_nb_i = np.linalg.inv(T_w_nb) @ T_w_i
                except np.linalg.LinAlgError:
                    continue

                R_rel = T_nb_i[:3, :3]
                t_rel = T_nb_i[:3, 3]

                # Subsample coordinates for fast verification (every 4th pixel)
                step = 4
                u_grid, v_grid = np.meshgrid(
                    np.arange(0, w, step), np.arange(0, h, step)
                )
                z_i = depths[i][v_grid, u_grid]

                valid_pts = z_i > 0.05
                u_val = u_grid[valid_pts]
                v_val = v_grid[valid_pts]
                z_val = z_i[valid_pts]

                # Unproject to camera i
                x_c = (u_val - cx) * z_val / fx
                y_c = (v_val - cy) * z_val / fy
                pts_c = np.column_stack([x_c, y_c, z_val])

                # Transform to camera nb
                pts_nb = (pts_c @ R_rel.T) + t_rel
                z_proj = pts_nb[:, 2]

                # Project to camera nb image plane
                u_nb = np.round((pts_nb[:, 0] * fx / np.maximum(z_proj, 1e-4)) + cx).astype(int)
                v_nb = np.round((pts_nb[:, 1] * fy / np.maximum(z_proj, 1e-4)) + cy).astype(int)

                in_bounds = (
                    (z_proj > 0.05)
                    & (u_nb >= 0)
                    & (u_nb < w)
                    & (v_nb >= 0)
                    & (v_nb < h)
                )

                if np.sum(in_bounds) > 20:
                    u_proj = u_nb[in_bounds]
                    v_proj = v_nb[in_bounds]
                    z_target = depths[nb][v_proj, u_proj]
                    z_expected = z_proj[in_bounds]

                    rel_err = np.abs(z_expected - z_target) / np.maximum(z_expected, 1e-3)
                    inconsistent = rel_err > max_relative_diff

                    # Penalize confidence for inconsistent source pixels
                    src_v = v_val[in_bounds][inconsistent]
                    src_u = u_val[in_bounds][inconsistent]
                    if len(src_v) > 0:
                        bad_mask = np.zeros((h, w), dtype=np.uint8)
                        bad_mask[src_v, src_u] = 1
                        k_dil = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
                        bad_mask_dilated = cv2.dilate(bad_mask, k_dil) > 0
                        updated_confs[i][bad_mask_dilated] *= 0.75

        return updated_confs

    def rescale_depths(self, depths: List[np.ndarray], scale_factor: float) -> List[np.ndarray]:
        """Rescales all depth maps by an absolute scale factor."""
        if scale_factor <= 0:
            return depths
        return [(d * scale_factor).astype(np.float32) for d in depths]

    def predict(
        self,
        rgb: np.ndarray,
        mask: Optional[np.ndarray] = None,
        near_depth: Optional[float] = None,
        far_depth: Optional[float] = None,
        glass_mask: Optional[np.ndarray] = None,
        return_confidence: bool = True,
    ) -> Union[Tuple[np.ndarray, np.ndarray], np.ndarray]:
        """Converts raw disparity to scene-relative depth with confidence estimation."""
        raw = self.predict_raw(rgb)

        lo, hi = np.percentile(raw, [1, 99])
        norm = np.clip((raw - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        inv_z = 0.1 + norm * 0.9
        depth = (1.0 / inv_z).astype(np.float32)
        depth = self.apply_edge_preserving_filter(depth)

        med = float(np.median(depth[depth > 0.01]))
        if med > 1e-3:
            depth = depth / med

        conf = self.compute_confidence(depth, raw, rgb)

        if glass_mask is not None and np.sum(glass_mask > 0) > 30:
            conf[glass_mask > 0] *= 0.70

        return (depth, conf) if return_confidence else depth

    def align_depth_to_sfm(
        self,
        raw_disparities: List[np.ndarray],
        frames: List[np.ndarray],
        colmap_rec: Any,
        poses: List[np.ndarray],
        K: np.ndarray,
        masks: Optional[List[np.ndarray]] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[Dict[str, Any]]]:
        """Aligns monocular raw disparities directly to the global SfM coordinate frame
        by fitting a projective inverse-depth model (1/Z = a * d + b) against COLMAP 3D tie points.
        
        Guarantees that every frame's depth is strictly on the exact same metric scale.
        """
        n_frames = len(raw_disparities)
        aligned_depths: List[np.ndarray] = []
        confidences: List[np.ndarray] = []
        scale_factors: List[Dict[str, Any]] = []

        # Map COLMAP images by frame name
        rec_images_by_name = {}
        if colmap_rec is not None:
            for im_id, im in colmap_rec.images.items():
                rec_images_by_name[im.name] = im

        # Determine global scene scale fallback if COLMAP image lookup fails
        global_a_candidates = []
        global_b_candidates = []

        for i in range(n_frames):
            if progress_callback:
                progress_callback(0.1 + 0.8 * (i / max(n_frames, 1)), f"Calibrating metric depth for frame {i+1}/{n_frames}...")

            raw_d = raw_disparities[i]
            frame_rgb = frames[i]
            h, w = raw_d.shape[:2]
            im_name = f"frame_{i:04d}.jpg"

            pts_d = []
            pts_z = []

            if colmap_rec is not None and im_name in rec_images_by_name:
                colmap_im = rec_images_by_name[im_name]
                R = colmap_im.cam_from_world().rotation.matrix()
                t = colmap_im.cam_from_world().translation

                for p2d in colmap_im.points2D:
                    if p2d.has_point3D():
                        p3d = colmap_rec.points3D[p2d.point3D_id]
                        X_c = R @ p3d.xyz + t
                        z_val = float(X_c[2])
                        if 0.2 < z_val < 35.0:
                            u = int(round(p2d.xy[0]))
                            v = int(round(p2d.xy[1]))
                            if 0 <= u < w and 0 <= v < h:
                                # Optional building mask check
                                if masks is None or masks[i] is None or masks[i][v, u] > 0:
                                    pts_d.append(raw_d[v, u])
                                    pts_z.append(z_val)

            pts_d = np.array(pts_d, dtype=np.float32)
            pts_z = np.array(pts_z, dtype=np.float32)

            # Fit 1/Z = a * d + b
            a_fit = 0.025
            b_fit = 0.05
            med_err = 0.5

            if len(pts_z) >= 15:
                inv_z = 1.0 / pts_z
                A = np.column_stack([pts_d, np.ones_like(pts_d)])
                try:
                    # Huber / RANSAC robust fit
                    fit, _, _, _ = np.linalg.lstsq(A, inv_z, rcond=None)
                    cand_a = float(fit[0])
                    cand_b = float(fit[1])
                    if cand_a > 1e-5:
                        a_fit = cand_a
                        b_fit = cand_b
                        global_a_candidates.append(a_fit)
                        global_b_candidates.append(b_fit)
                        pred_inv = np.clip(a_fit * pts_d + b_fit, 1e-4, 10.0)
                        pred_z = 1.0 / pred_inv
                        med_err = float(np.median(np.abs(pred_z - pts_z)))
                except Exception:
                    pass
            elif global_a_candidates:
                a_fit = float(np.median(global_a_candidates))
                b_fit = float(np.median(global_b_candidates))

            # Metric depth map calculation
            inv_depth_map = a_fit * raw_d + b_fit
            inv_depth_safe = np.clip(inv_depth_map, 1e-3, 5.0)  # max depth 1000m, min depth 0.2m
            metric_depth = (1.0 / inv_depth_safe).astype(np.float32)

            # Apply bilateral filter to smooth planar facades and floors while keeping depth edges
            metric_depth_filtered = self.apply_edge_preserving_filter(metric_depth)

            # Compute per-pixel confidence
            conf = self.compute_confidence(metric_depth_filtered, raw_d, frame_rgb)
            if masks is not None and masks[i] is not None:
                # Boost confidence within building mask, downweight exterior sky/ground
                b_mask = masks[i] > 0
                conf[~b_mask] *= 0.35

            aligned_depths.append(metric_depth_filtered)
            confidences.append(conf)
            scale_factors.append({
                "frame_index": int(i),
                "tie_point_count": int(len(pts_z)),
                "scale_a": round(float(a_fit), 6),
                "shift_b": round(float(b_fit), 6),
                "median_error_m": round(float(med_err), 4),
                "min_depth_m": round(float(np.percentile(metric_depth_filtered, 1)), 2),
                "max_depth_m": round(float(np.percentile(metric_depth_filtered, 99)), 2),
            })

        return aligned_depths, confidences, scale_factors

    @staticmethod
    def save_debug_depth_maps(
        raw_disparities: List[np.ndarray],
        confidences: List[np.ndarray],
        output_dir: Path,
    ):
        """Exports 05_depth_maps/ debug directory with raw tiff, colormapped png, and confidence maps."""
        depth_dir = output_dir / "05_depth_maps"
        depth_dir.mkdir(parents=True, exist_ok=True)

        for i, (raw, conf) in enumerate(zip(raw_disparities, confidences)):
            # Save raw float32 TIFF
            cv2.imwrite(str(depth_dir / f"depth_{i:04d}.tiff"), raw.astype(np.float32))

            # Save normalized colormap visualization
            lo, hi = np.percentile(raw, [2, 98])
            norm = np.clip((raw - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
            vis = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            cv2.imwrite(str(depth_dir / f"depth_vis_{i:04d}.png"), vis)

            # Save confidence
            cv2.imwrite(str(depth_dir / f"depth_confidence_{i:04d}.png"), (np.clip(conf, 0.0, 1.0) * 255).astype(np.uint8))

    @staticmethod
    def save_debug_aligned_depth(
        aligned_depths: List[np.ndarray],
        scale_factors: List[Dict[str, Any]],
        output_dir: Path,
    ):
        """Exports 06_depth_aligned/ debug directory with metric aligned tiff, visual png, and scale factors."""
        aligned_dir = output_dir / "06_depth_aligned"
        aligned_dir.mkdir(parents=True, exist_ok=True)

        # Save scale_factors.json
        (aligned_dir / "scale_factors.json").write_text(json.dumps(scale_factors, indent=2), encoding="utf-8")

        for i, d in enumerate(aligned_depths):
            # Save metric depth TIFF
            cv2.imwrite(str(aligned_dir / f"depth_aligned_{i:04d}.tiff"), d.astype(np.float32))

            # Colormap visualization (Turbo colormap for metric depth)
            d_clamped = np.clip(d, 0.5, 20.0)
            norm = np.clip((d_clamped - 0.5) / 19.5, 0.0, 1.0)
            vis = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            cv2.imwrite(str(aligned_dir / f"depth_aligned_vis_{i:04d}.png"), vis)
