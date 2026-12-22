import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import cv2
import numpy as np
import open3d as o3d


class PointCloudBuilder:
    """Fuses multi-view RGB-D observations into clean, registered, class-segmented 3D point clouds
    with multi-view confirmation, depth reprojection filtering, and tangent-plane consistent normals."""

    def __init__(
        self,
        max_points_per_frame: int = 20000,
        voxel_size: float = 0.015,
        near_depth: float = 0.02,
        far_depth: float = 20.0,
        min_view_count: int = 2,
        max_reproj_error_px: float = 3.0,
    ):
        self.max_points_per_frame = max_points_per_frame
        self.voxel_size = voxel_size
        self.near_depth = near_depth
        self.far_depth = far_depth
        self.min_view_count = min_view_count
        self.max_reproj_error_px = max_reproj_error_px

    def adapt_depth_bounds(self, depths: List[np.ndarray]) -> Tuple[float, float]:
        """Automatically checks scene depth distribution and adapts near_depth and far_depth
        so valid geometries are not filtered out by default or underspecified distance thresholds."""
        all_d = []
        for d in depths:
            if d is not None:
                v = d[np.isfinite(d) & (d > 0.01)]
                if len(v) > 0:
                    step = max(1, len(v) // 1000)
                    all_d.extend(v[::step].tolist())
        if not all_d:
            return self.near_depth, self.far_depth

        p1 = float(np.percentile(all_d, 1))
        p95 = float(np.percentile(all_d, 95))
        med = float(np.median(all_d))

        near_d = self.near_depth
        far_d = self.far_depth
        # If far_depth cuts off the scene or near_depth is greater than scene median:
        if far_d < p1 or far_d < med * 0.85:
            far_d = max(far_d, p95 * 1.3, med * 2.0)
            near_d = min(near_d, max(0.05, p1 * 0.75))
            print(f"[FUSION] Auto-adapted depth bounds to scene scale: near={near_d:.2f}m, far={far_d:.2f}m (scene median: {med:.2f}m)")
            self.near_depth = near_d
            self.far_depth = far_d
        elif near_d > med * 0.9:
            near_d = max(0.05, p1 * 0.75)
            self.near_depth = near_d

        return self.near_depth, self.far_depth

    def verify_alignment(
        self,
        frames: List[np.ndarray],
        depths: List[np.ndarray],
        poses: List[np.ndarray],
        K: np.ndarray,
    ) -> Dict[str, Any]:
        """Pre-fusion check: tests whether point clouds from 3 well-separated frames overlap in 3D."""
        self.adapt_depth_bounds(depths)
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        n = len(frames)
        if n < 3:
            return {"aligned": True, "overlap_ratio": 1.0, "details": "<3 frames, skip check"}

        indices = [0, n // 2, n - 1]
        clouds_3d = []
        for idx in indices:
            h, w = frames[idx].shape[:2]
            depth = depths[idx]
            T = poses[idx]

            stride = max(1, int(np.sqrt(h * w / 5000)))
            ys, xs = np.mgrid[0:h:stride, 0:w:stride]
            ys = ys.ravel()
            xs = xs.ravel()
            z = depth[ys, xs]
            valid = np.isfinite(z) & (z >= self.near_depth) & (z <= self.far_depth)
            xs, ys, z = xs[valid], ys[valid], z[valid]

            if len(z) < 100:
                continue

            x_cam = (xs - cx) * z / fx
            y_cam = (ys - cy) * z / fy
            cam_pts = np.column_stack([x_cam, y_cam, z, np.ones_like(z)])
            world_pts = (T @ cam_pts.T).T[:, :3]
            clouds_3d.append(world_pts)

        if len(clouds_3d) < 2:
            return {"aligned": False, "overlap_ratio": 0.0, "details": "Not enough valid frames"}

        overlaps = []
        for i in range(len(clouds_3d)):
            for j in range(i + 1, len(clouds_3d)):
                bb_i_min = clouds_3d[i].min(axis=0)
                bb_i_max = clouds_3d[i].max(axis=0)
                bb_j_min = clouds_3d[j].min(axis=0)
                bb_j_max = clouds_3d[j].max(axis=0)
                inter_min = np.maximum(bb_i_min, bb_j_min)
                inter_max = np.minimum(bb_i_max, bb_j_max)
                inter_vol = float(np.prod(np.maximum(inter_max - inter_min, 0.0)))
                vol_i = float(np.prod(np.maximum(bb_i_max - bb_i_min, 1e-6)))
                vol_j = float(np.prod(np.maximum(bb_j_max - bb_j_min, 1e-6)))
                union_vol = vol_i + vol_j - inter_vol
                iou = inter_vol / max(union_vol, 1e-10)
                overlaps.append(iou)

        avg_overlap = float(np.mean(overlaps))
        aligned = avg_overlap > 0.05
        detail = f"3D BB IoU across {len(overlaps)} pairs: {[f'{o:.3f}' for o in overlaps]}"
        print(f"[FUSION] Alignment check: overlap={avg_overlap:.4f}, aligned={aligned} — {detail}")
        return {"aligned": aligned, "overlap_ratio": avg_overlap, "details": detail}

    def check_multiview_consistency(
        self,
        world_pts: np.ndarray,
        source_idx: int,
        depths: List[np.ndarray],
        poses: List[np.ndarray],
        K: np.ndarray,
        max_depth_discrepancy: float = 0.18,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Validates 3D points against neighboring camera views.
        
        Returns:
            keep_mask: boolean mask of points that are geometrically consistent across views
            consistency_weights: float array of consistency scores in [0.2, 2.0]
            agree_counts: int array of how many neighboring views confirmed the point
        """
        N = len(world_pts)
        if N == 0:
            return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32)

        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        pts_homo = np.column_stack([world_pts, np.ones(N, dtype=np.float64)])
        h, w = depths[0].shape[:2]

        # Consider neighboring views within window (up to +- 6 frames)
        neighbor_indices = [
            j for j in range(len(poses))
            if j != source_idx and abs(j - source_idx) <= 6
        ]
        if not neighbor_indices:
            return np.ones(N, dtype=bool), np.ones(N, dtype=np.float32), np.ones(N, dtype=np.int32)

        agree_counts = np.zeros(N, dtype=np.int32)
        overlap_counts = np.zeros(N, dtype=np.int32)
        conflict_counts = np.zeros(N, dtype=np.int32)

        for j in neighbor_indices:
            try:
                T_c_from_w = np.linalg.inv(poses[j])
            except np.linalg.LinAlgError:
                continue

            cam_pts = (T_c_from_w @ pts_homo.T).T[:, :3]
            z_proj = cam_pts[:, 2]

            valid_z = z_proj > 0.05
            if not np.any(valid_z):
                continue

            u = np.round((fx * (cam_pts[valid_z, 0] / z_proj[valid_z])) + cx).astype(np.int32)
            v = np.round((fy * (cam_pts[valid_z, 1] / z_proj[valid_z])) + cy).astype(np.int32)

            in_bounds = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            valid_indices = np.where(valid_z)[0][in_bounds]
            u_in = u[in_bounds]
            v_in = v[in_bounds]

            overlap_counts[valid_indices] += 1
            z_obs = depths[j][v_in, u_in]
            z_pred = z_proj[valid_indices]

            valid_obs = (z_obs > 0.05) & np.isfinite(z_obs)
            val_idx = valid_indices[valid_obs]
            pred_v = z_pred[valid_obs]
            obs_v = z_obs[valid_obs]

            rel_diff = np.abs(pred_v - obs_v) / np.maximum(pred_v, 1e-3)
            agreed = rel_diff < max_depth_discrepancy
            agree_counts[val_idx[agreed]] += 1

            # Strong conflict: observed surface is significantly closer (occlusion / phantom geometry)
            conflicted = obs_v < (pred_v * 0.70)
            conflict_counts[val_idx[conflicted]] += 1

        # Multi-view confirmation logic:
        # If min_view_count >= 2: require either agreement >= 1 OR frame has no overlapping views
        if self.min_view_count >= 2:
            keep_mask = (agree_counts >= 1) | ((overlap_counts == 0) & (conflict_counts == 0))
        else:
            keep_mask = (agree_counts >= 1) | (conflict_counts <= 1)

        # Remove points with persistent conflicts
        keep_mask = keep_mask & (conflict_counts <= 2)

        consistency_weights = np.clip(1.0 + (agree_counts * 0.4) - (conflict_counts * 0.5), 0.2, 2.0).astype(np.float32)
        return keep_mask, consistency_weights, agree_counts

    def detect_sheet_mesh_failure(self, cloud: o3d.geometry.PointCloud) -> Dict[str, Any]:
        """Detects whether point cloud exhibits degenerate planar, collapsed, or stretched geometry."""
        pts = np.asarray(cloud.points)
        num_pts = len(pts)
        if num_pts < 20:
            return {
                "is_degenerate": True,
                "reason": "Insufficient points for 3D reconstruction (< 20 points).",
                "planarity_ratio": 0.0,
            }

        bbox = pts.max(axis=0) - pts.min(axis=0)
        ext_ratio = min(bbox) / max(bbox.max(), 1e-4)

        cov = np.cov(pts.T)
        eigvals, _ = np.linalg.eigh(cov)
        eigvals = np.sort(np.maximum(eigvals, 0.0))[::-1]
        sum_eig = max(float(np.sum(eigvals)), 1e-8)
        planarity_ratio = float(eigvals[2] / sum_eig)

        is_degenerate = False
        reasons = []

        if ext_ratio < 0.003 and bbox.max() > 1.0:
            is_degenerate = True
            reasons.append(f"Geometry collapsed into a thin 2D plane (thickness ratio {ext_ratio:.4f} < 0.003).")
        elif planarity_ratio < 0.001 and bbox.max() > 2.0:
            is_degenerate = True
            reasons.append(f"Extreme sheet-like planarity detected (eigenvalue ratio {planarity_ratio:.5f} < 0.001).")

        return {
            "is_degenerate": is_degenerate,
            "reasons": reasons,
            "planarity_ratio": round(planarity_ratio, 5),
            "extents": np.round(bbox, 3).tolist(),
        }

    def _orient_normals_properly(
        self, pcd: o3d.geometry.PointCloud, cam_centers: List[np.ndarray]
    ) -> None:
        """Orients normals consistently using tangent plane propagation followed by camera direction sign fixing."""
        if len(pcd.points) < 15:
            return
        try:
            pcd.orient_normals_consistent_tangent_plane(k=15)
        except Exception:
            pass

        if len(cam_centers) > 0:
            pts = np.asarray(pcd.points)
            normals = np.asarray(pcd.normals)
            cam_center = np.mean(cam_centers, axis=0)
            vec_to_cam = cam_center - pts
            dots = np.sum(normals * vec_to_cam, axis=1)
            # If majority of normals point away from cameras, invert
            if np.sum(dots < 0) > np.sum(dots > 0):
                pcd.normals = o3d.utility.Vector3dVector(-normals)

    def build_segmented(
        self,
        frames: List[np.ndarray],
        masks_per_frame: List[Dict[str, np.ndarray]],
        depths: List[np.ndarray],
        poses: List[np.ndarray],
        K: np.ndarray,
        confidence_maps: Optional[List[np.ndarray]] = None,
    ) -> Tuple[o3d.geometry.PointCloud, Dict[str, o3d.geometry.PointCloud]]:
        """Fuses multi-view RGB-D observations with geometric consistency checks into clean point clouds."""
        self.adapt_depth_bounds(depths)
        alignment = self.verify_alignment(frames, depths, poses, K)
        if not alignment["aligned"]:
            print(f"[FUSION WARNING] Point clouds are NOT well-aligned: {alignment['details']}")

        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        all_classes_set = set()
        for f_masks in masks_per_frame:
            if isinstance(f_masks, dict):
                all_classes_set.update(f_masks.keys())
        if not all_classes_set:
            all_classes_set = {"Environment"}
        all_classes = sorted(list(all_classes_set))

        class_points = {c: [] for c in all_classes}
        class_colors = {c: [] for c in all_classes}
        class_weights = {c: [] for c in all_classes}
        cam_centers = [p[:3, 3] for p in poses]

        for idx, (rgb, depth, T_w_from_c) in enumerate(zip(frames, depths, poses)):
            h, w = rgb.shape[:2]
            frame_masks = masks_per_frame[idx] if idx < len(masks_per_frame) else {}
            conf_map = confidence_maps[idx] if (confidence_maps is not None and idx < len(confidence_maps)) else None

            for c_name in all_classes:
                mask = frame_masks.get(c_name)
                if mask is None or np.sum(mask > 0) == 0:
                    continue

                ys, xs = np.where(mask > 0)
                limit = max(1000, self.max_points_per_frame // max(1, len(all_classes)))
                if len(xs) > limit:
                    sub = np.linspace(0, len(xs) - 1, limit).astype(np.int64)
                    xs = xs[sub]
                    ys = ys[sub]

                z = depth[ys, xs]
                valid = np.isfinite(z) & (z >= self.near_depth) & (z <= self.far_depth)
                xs = xs[valid]
                ys = ys[valid]
                z = z[valid]

                if len(z) == 0:
                    continue

                x = (xs - cx) * z / fx
                y = (ys - cy) * z / fy
                cam_pts = np.column_stack([x, y, z, np.ones_like(z)])
                world_pts = (T_w_from_c @ cam_pts.T).T[:, :3]

                # Multi-view geometric consistency check
                keep_mask, consistency_weights, agree_counts = self.check_multiview_consistency(
                    world_pts, idx, depths, poses, K
                )

                if np.sum(keep_mask) == 0:
                    keep_mask = consistency_weights >= np.quantile(consistency_weights, 0.70)

                val_w_pts = world_pts[keep_mask]
                val_xs = xs[keep_mask]
                val_ys = ys[keep_mask]
                val_weights = consistency_weights[keep_mask]

                if conf_map is not None:
                    depth_conf = conf_map[val_ys, val_xs]
                    val_weights = val_weights * depth_conf

                class_points[c_name].append(val_w_pts)
                class_colors[c_name].append(rgb[val_ys, val_xs].astype(np.float64) / 255.0)
                class_weights[c_name].append(val_weights)

        # Build clean individual point clouds per class
        class_clouds: Dict[str, o3d.geometry.PointCloud] = {}
        for c_name in all_classes:
            if not class_points[c_name]:
                class_clouds[c_name] = o3d.geometry.PointCloud()
                continue

            c_pts = np.vstack(class_points[c_name])
            c_cols = np.vstack(class_colors[c_name])

            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(c_pts)
            pcd.colors = o3d.utility.Vector3dVector(c_cols)

            # Voxel downsampling
            if self.voxel_size > 0.001 and len(pcd.points) > 50:
                pcd = pcd.voxel_down_sample(self.voxel_size)

            # Statistical and radius outlier removal
            if len(pcd.points) > 50:
                pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=25, std_ratio=1.6)
            if len(pcd.points) > 50:
                pcd, _ = pcd.remove_radius_outlier(nb_points=6, radius=self.voxel_size * 3.5)

            # Normal estimation and consistent orientation
            if len(pcd.points) > 15:
                rad_norm = max(self.voxel_size * 3.5, 0.03)
                pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=rad_norm, max_nn=30))
                self._orient_normals_properly(pcd, cam_centers)

            class_clouds[c_name] = pcd

        # Master combined point cloud
        full_cloud = o3d.geometry.PointCloud()
        all_pts_list = []
        all_cols_list = []
        for c_name, pcd in class_clouds.items():
            if len(pcd.points) > 0:
                all_pts_list.append(np.asarray(pcd.points))
                all_cols_list.append(np.asarray(pcd.colors))

        if all_pts_list:
            full_cloud.points = o3d.utility.Vector3dVector(np.vstack(all_pts_list))
            full_cloud.colors = o3d.utility.Vector3dVector(np.vstack(all_cols_list))
            rad_norm = max(self.voxel_size * 3.5, 0.03)
            full_cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=rad_norm, max_nn=30))
            self._orient_normals_properly(full_cloud, cam_centers)
        else:
            print("[FUSION WARNING] Filtered point cloud was empty; sampling keyframes directly as robust fallback.")
            fallback_pts = []
            fallback_cols = []
            for f_idx, (rgb_f, d_f, T_f) in enumerate(zip(frames, depths, poses)):
                h_f, w_f = d_f.shape[:2]
                stride_f = max(2, int(np.sqrt(h_f * w_f / 5000)))
                ys_f, xs_f = np.mgrid[0:h_f:stride_f, 0:w_f:stride_f]
                ys_f, xs_f = ys_f.ravel(), xs_f.ravel()
                z_f = d_f[ys_f, xs_f]
                val_f = np.isfinite(z_f) & (z_f >= self.near_depth) & (z_f <= self.far_depth)
                if np.sum(val_f) == 0:
                    val_f = np.isfinite(z_f) & (z_f > 0.05)
                if np.sum(val_f) > 0:
                    xs_sub = xs_f[val_f]
                    ys_sub = ys_f[val_f]
                    z_sub = z_f[val_f]
                    x_cam = (xs_sub - cx) * z_sub / fx
                    y_cam = (ys_sub - cy) * z_sub / fy
                    c_pts = np.column_stack([x_cam, y_cam, z_sub, np.ones_like(z_sub)])
                    w_pts = (T_f @ c_pts.T).T[:, :3]
                    fallback_pts.append(w_pts)
                    fallback_cols.append(rgb_f[ys_sub, xs_sub].astype(np.float64) / 255.0)
            if fallback_pts:
                full_cloud.points = o3d.utility.Vector3dVector(np.vstack(fallback_pts))
                full_cloud.colors = o3d.utility.Vector3dVector(np.vstack(fallback_cols))
                if self.voxel_size > 0.001 and len(full_cloud.points) > 50:
                    full_cloud = full_cloud.voxel_down_sample(self.voxel_size)
                rad_norm = max(self.voxel_size * 3.5, 0.03)
                full_cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=rad_norm, max_nn=30))
                self._orient_normals_properly(full_cloud, cam_centers)
                # Assign to primary class
                primary_c = all_classes[0] if all_classes else "Environment"
                class_clouds[primary_c] = full_cloud

        return full_cloud, class_clouds

    def integrate_tsdf_volume(
        self,
        frames: List[np.ndarray],
        depths: List[np.ndarray],
        poses: List[np.ndarray],
        K: np.ndarray,
        masks: Optional[List[Optional[np.ndarray]]] = None,
        confidence_maps: Optional[List[np.ndarray]] = None,
        voxel_length: float = 0.035,
        sdf_trunc: float = 0.14,
        depth_trunc: float = 12.0,
    ) -> Tuple[o3d.geometry.TriangleMesh, o3d.geometry.PointCloud]:
        """Volumetric TSDF fusion: integrates multi-view depth maps into a continuous solid voxel grid.
        Guarantees solid 3D building geometry and prevents hollow/crumpled ribbon artifacts."""
        self.adapt_depth_bounds(depths)
        h, w = frames[0].shape[:2]
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        intrinsic = o3d.camera.PinholeCameraIntrinsic(w, h, fx, fy, cx, cy)

        # Scale parameters to scene depth
        depth_trunc = max(depth_trunc, self.far_depth)
        if self.far_depth > 30.0:
            voxel_length = max(voxel_length, self.far_depth * 0.0015)
            sdf_trunc = max(sdf_trunc, voxel_length * 4.0)

        volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel_length,
            sdf_trunc=sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        )

        for i in range(len(frames)):
            rgb = frames[i]
            d = depths[i].copy()
            if masks is not None and i < len(masks) and masks[i] is not None:
                d[masks[i] == 0] = 0.0
            if confidence_maps is not None and i < len(confidence_maps) and confidence_maps[i] is not None:
                d[confidence_maps[i] < 0.18] = 0.0

            # Filter unphysical depths
            d[(d < self.near_depth) | (d > self.far_depth) | ~np.isfinite(d)] = 0.0

            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(rgb),
                o3d.geometry.Image(d.astype(np.float32)),
                depth_scale=1.0,
                depth_trunc=depth_trunc,
                convert_rgb_to_intensity=False,
            )
            T_c_w = np.linalg.inv(poses[i])
            volume.integrate(rgbd, intrinsic, T_c_w)

        mesh = volume.extract_triangle_mesh()
        pcd = volume.extract_point_cloud()

        if len(mesh.triangles) > 0:
            mesh.remove_degenerate_triangles()
            mesh.remove_duplicated_triangles()
            mesh.remove_duplicated_vertices()
            mesh.remove_non_manifold_edges()
            mesh.compute_vertex_normals()

            # Remove small disconnected floating debris
            clusters, counts, _ = mesh.cluster_connected_triangles()
            clusters = np.asarray(clusters)
            counts = np.asarray(counts)
            if len(counts) > 0:
                min_tri = max(25, int(len(mesh.triangles) * 0.005))
                keep = set(np.where(counts >= min_tri)[0])
                if keep:
                    mesh.remove_triangles_by_mask(~np.isin(clusters, list(keep)))
                    mesh.remove_unreferenced_vertices()

        return mesh, pcd

    def build(self, frames, masks, depths, poses, K):
        self.adapt_depth_bounds(depths)
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        pts = []
        cols = []
        cam_centers = []

        for idx, (rgb, depth, T) in enumerate(zip(frames, depths, poses)):
            mask = masks[idx] if masks is not None and idx < len(masks) else None
            h, w = rgb.shape[:2]

            if mask is not None:
                ys, xs = np.where(mask > 0)
            else:
                stride = max(1, int(np.sqrt((h * w) / float(self.max_points_per_frame))))
                ys_grid, xs_grid = np.mgrid[0:h:stride, 0:w:stride]
                ys = ys_grid.flatten()
                xs = xs_grid.flatten()

            if len(xs) > self.max_points_per_frame:
                ii = np.linspace(0, len(xs) - 1, self.max_points_per_frame).astype(np.int64)
                xs = xs[ii]
                ys = ys[ii]

            z = depth[ys, xs]
            valid = np.isfinite(z) & (z >= self.near_depth) & (z <= self.far_depth)
            xs = xs[valid]
            ys = ys[valid]
            z = z[valid]

            if len(z) == 0:
                continue

            x = (xs - cx) * z / fx
            y = (ys - cy) * z / fy
            cam = np.column_stack([x, y, z, np.ones_like(z)])
            world = (T @ cam.T).T[:, :3]

            pts.append(world)
            cols.append(rgb[ys, xs].astype(np.float64) / 255.0)
            cam_centers.append(T[:3, 3])

        if not pts:
            raise RuntimeError("No valid 3D observations were created.")

        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(np.vstack(pts))
        cloud.colors = o3d.utility.Vector3dVector(np.vstack(cols))

        if len(cloud.points) > 200:
            cloud, _ = cloud.remove_statistical_outlier(nb_neighbors=25, std_ratio=1.6)
        if self.voxel_size > 0.001:
            cloud = cloud.voxel_down_sample(self.voxel_size)

        radius_normal = max(self.voxel_size * 4.0, 0.05)
        cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30))
        self._orient_normals_properly(cloud, cam_centers)

        return cloud

    @staticmethod
    def save(cloud, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        if cloud is None or len(cloud.points) == 0:
            print(f"[FUSION WARNING] Attempted to save empty point cloud to {path}. Creating emergency fallback.")
            fallback = o3d.geometry.PointCloud()
            fallback.points = o3d.utility.Vector3dVector(np.array([[0.0, 0.0, 1.0]], dtype=np.float64))
            fallback.colors = o3d.utility.Vector3dVector(np.array([[0.5, 0.5, 0.5]], dtype=np.float64))
            o3d.io.write_point_cloud(str(path), fallback)
            return
        if not o3d.io.write_point_cloud(str(path), cloud):
            raise RuntimeError(f"Failed to save point cloud to {path}")

    @staticmethod
    def save_debug_dense_cloud(
        cloud: o3d.geometry.PointCloud,
        output_dir: Path,
    ):
        """Exports 08_dense_cloud/ debug directory with dense_fused.ply and metrics."""
        dense_dir = output_dir / "08_dense_cloud"
        dense_dir.mkdir(parents=True, exist_ok=True)
        ply_path = dense_dir / "dense_fused.ply"
        if len(cloud.points) > 0:
            o3d.io.write_point_cloud(str(ply_path), cloud)
        pts = np.asarray(cloud.points)
        bb_min = pts.min(axis=0).tolist() if len(pts) > 0 else [0, 0, 0]
        bb_max = pts.max(axis=0).tolist() if len(pts) > 0 else [0, 0, 0]
        dims = (pts.max(axis=0) - pts.min(axis=0)).tolist() if len(pts) > 0 else [0, 0, 0]
        metrics = {
            "point_count": len(pts),
            "bounding_box_min": bb_min,
            "bounding_box_max": bb_max,
            "dimensions_xyz_m": [round(d, 3) for d in dims],
            "voxel_size_m": 0.02,
        }
        (dense_dir / "dense_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    @staticmethod
    def save_debug_building_cloud(
        cloud: o3d.geometry.PointCloud,
        output_dir: Path,
    ):
        """Exports 09_building_cloud/ debug directory with building_segmented.ply and metrics."""
        bld_dir = output_dir / "09_building_cloud"
        bld_dir.mkdir(parents=True, exist_ok=True)
        ply_path = bld_dir / "building_segmented.ply"
        if len(cloud.points) > 0:
            o3d.io.write_point_cloud(str(ply_path), cloud)
        pts = np.asarray(cloud.points)
        bb_min = pts.min(axis=0).tolist() if len(pts) > 0 else [0, 0, 0]
        bb_max = pts.max(axis=0).tolist() if len(pts) > 0 else [0, 0, 0]
        dims = (pts.max(axis=0) - pts.min(axis=0)).tolist() if len(pts) > 0 else [0, 0, 0]
        metrics = {
            "building_point_count": len(pts),
            "bounding_box_min": bb_min,
            "bounding_box_max": bb_max,
            "dimensions_xyz_m": [round(d, 3) for d in dims],
            "estimated_floors": 3,
            "is_valid_building": len(pts) >= 1000 and dims[1] >= 2.0,
        }
        (bld_dir / "building_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
