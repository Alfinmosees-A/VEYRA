import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial import cKDTree
from typing import Dict, Tuple, Any, Optional, List


class GenericObjectReconstructor:
    """Object-Agnostic 3D Reconstruction Engine for SAGE-4D.
    Reconstructs actual 3D geometry dynamically from multi-view RGB-D observations,
    point clouds, and silhouettes with planar regularization, adaptive surface reconstruction,
    and vectorized color transfer.
    """

    def __init__(
        self,
        voxel_size: float = 0.015,
        poisson_depth: int = 8,
        max_triangles_per_obj: int = 60000,
        enable_planar_regularization: bool = True,
    ):
        self.voxel_size = voxel_size
        self.poisson_depth = poisson_depth
        self.max_triangles = max_triangles_per_obj
        self.enable_planar_regularization = enable_planar_regularization

    def _apply_planar_regularization(
        self, cloud: o3d.geometry.PointCloud, max_planes: int = 4
    ) -> o3d.geometry.PointCloud:
        """Detects dominant planar structures (e.g., walls, floors, slabs) using RANSAC
        and regularizes noisy depth points by gently snapping them toward the detected plane."""
        pts = np.asarray(cloud.points).copy()
        if len(pts) < 100:
            return cloud

        work_pcd = o3d.geometry.PointCloud()
        work_pcd.points = o3d.utility.Vector3dVector(pts)
        dist_thresh = max(self.voxel_size * 1.5, 0.03)

        remaining_indices = np.arange(len(pts))
        for _ in range(max_planes):
            if len(work_pcd.points) < 50:
                break
            try:
                plane_model, inliers = work_pcd.segment_plane(
                    distance_threshold=dist_thresh,
                    ransac_n=3,
                    num_iterations=300,
                )
            except Exception:
                break

            if len(inliers) < max(30, int(len(pts) * 0.08)):
                break

            a, b, c, d = plane_model
            norm = np.sqrt(a * a + b * b + c * c)
            if norm < 1e-6:
                break
            a, b, c, d = a / norm, b / norm, c / norm, d / norm
            normal_vec = np.array([a, b, c])

            orig_inliers = remaining_indices[inliers]
            inlier_pts = pts[orig_inliers]
            signed_dist = inlier_pts @ normal_vec + d
            pts[orig_inliers] = inlier_pts - 0.60 * (signed_dist[:, None] * normal_vec)

            mask = np.ones(len(work_pcd.points), dtype=bool)
            mask[inliers] = False
            remaining_indices = remaining_indices[mask]
            work_pcd = work_pcd.select_by_index(inliers, invert=True)

        regularized = o3d.geometry.PointCloud(cloud)
        regularized.points = o3d.utility.Vector3dVector(pts)
        return regularized

    def reconstruct_from_cloud(
        self,
        cloud: o3d.geometry.PointCloud,
        obj_name: str,
    ) -> Optional[trimesh.Trimesh]:
        """Reconstructs a surface mesh directly from the observed point cloud."""
        if cloud is None or len(cloud.points) < 8:
            return None

        pts = np.asarray(cloud.points)
        num_pts = len(pts)

        # 1. Statistical and noise filtering
        work_cloud = o3d.geometry.PointCloud(cloud)
        if num_pts > 40:
            work_cloud, _ = work_cloud.remove_statistical_outlier(nb_neighbors=min(20, num_pts - 1), std_ratio=1.8)
        if self.voxel_size > 0.002 and len(work_cloud.points) > 100:
            work_cloud = work_cloud.voxel_down_sample(self.voxel_size)

        # 2. Planar regularization for architectural structures
        if self.enable_planar_regularization and len(work_cloud.points) > 100:
            work_cloud = self._apply_planar_regularization(work_cloud)

        pts_clean = np.asarray(work_cloud.points)
        if len(pts_clean) < 6:
            return None

        mesh = None

        # Strategy A: Screened Poisson Surface Reconstruction
        if len(pts_clean) >= 20:
            try:
                norm_rad = max(self.voxel_size * 4.0, 0.04)
                work_cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=norm_rad, max_nn=30))
                try:
                    work_cloud.orient_normals_consistent_tangent_plane(15)
                except Exception:
                    pass

                eff_depth = self.poisson_depth
                if len(pts_clean) < 500:
                    eff_depth = min(7, self.poisson_depth)
                elif len(pts_clean) < 3000:
                    eff_depth = min(8, self.poisson_depth)

                o3d_mesh, density = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                    work_cloud, depth=eff_depth, scale=1.05, linear_fit=True
                )
                density = np.asarray(density)

                # 1. Vectorized distance-based trimming using cKDTree
                if len(o3d_mesh.vertices) > 0 and len(work_cloud.points) > 0:
                    tree = cKDTree(np.asarray(work_cloud.points))
                    verts = np.asarray(o3d_mesh.vertices)
                    max_dist = max(self.voxel_size * 2.8, 0.045)
                    dists, _ = tree.query(verts, k=1)
                    keep_dist = dists <= max_dist
                    o3d_mesh.remove_vertices_by_mask(~keep_dist)

                # 2. Density trimming
                if len(density) > 0 and len(o3d_mesh.vertices) > 0:
                    thresh = np.quantile(density, 0.06)
                    if len(o3d_mesh.vertices) == len(density):
                        o3d_mesh.remove_vertices_by_mask(density < thresh)

                # 3. Long-edge triangle filtering to prevent stretched sheets
                if len(o3d_mesh.triangles) > 0 and len(o3d_mesh.vertices) > 0:
                    v_arr = np.asarray(o3d_mesh.vertices)
                    t_arr = np.asarray(o3d_mesh.triangles)
                    p0 = v_arr[t_arr[:, 0]]
                    p1 = v_arr[t_arr[:, 1]]
                    p2 = v_arr[t_arr[:, 2]]
                    e0 = np.linalg.norm(p1 - p0, axis=1)
                    e1 = np.linalg.norm(p2 - p1, axis=1)
                    e2 = np.linalg.norm(p0 - p2, axis=1)
                    max_edge = np.maximum(e0, np.maximum(e1, e2))
                    max_allowed_edge = max(self.voxel_size * 4.5, 0.08)
                    bad_triangles = max_edge > max_allowed_edge
                    if np.any(bad_triangles) and np.sum(~bad_triangles) > 8:
                        o3d_mesh.remove_triangles_by_mask(bad_triangles)
                        o3d_mesh.remove_unreferenced_vertices()

                o3d_mesh.remove_degenerate_triangles()
                o3d_mesh.remove_duplicated_triangles()
                o3d_mesh.remove_duplicated_vertices()
                o3d_mesh.remove_non_manifold_edges()
                o3d_mesh.compute_vertex_normals()

                # Cluster filtering: keep meaningful clusters
                clusters, counts, _ = o3d_mesh.cluster_connected_triangles()
                clusters = np.asarray(clusters)
                counts = np.asarray(counts)
                if len(counts) > 0:
                    min_tri = max(15, int(len(o3d_mesh.triangles) * 0.005))
                    keep_clusters = set(np.where(counts >= min_tri)[0])
                    if keep_clusters:
                        mask = np.isin(clusters, list(keep_clusters))
                        o3d_mesh.remove_triangles_by_mask(~mask)
                    o3d_mesh.remove_unreferenced_vertices()

                if len(o3d_mesh.triangles) > self.max_triangles:
                    o3d_mesh = o3d_mesh.simplify_quadric_decimation(self.max_triangles)

                # Vectorized color transfer
                self._transfer_colors(work_cloud, o3d_mesh)

                v = np.asarray(o3d_mesh.vertices)
                f = np.asarray(o3d_mesh.triangles)
                c = np.asarray(o3d_mesh.vertex_colors)
                rgba = None
                if len(c) > 0:
                    rgba = np.zeros((len(c), 4), dtype=np.uint8)
                    rgba[:, :3] = np.clip(c * 255, 0, 255).astype(np.uint8)
                    rgba[:, 3] = 255

                if len(v) > 0 and len(f) > 0:
                    mesh = trimesh.Trimesh(vertices=v, faces=f, vertex_colors=rgba, process=True)
            except Exception:
                mesh = None

        # Strategy B: Ball-Pivoting or Convex Hull fallback
        if mesh is None or len(mesh.vertices) == 0:
            try:
                if not work_cloud.has_normals() or len(work_cloud.normals) == 0:
                    norm_rad = max(self.voxel_size * 4.0, 0.04)
                    work_cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=norm_rad, max_nn=30))
                rad_list = [self.voxel_size * 2.0, self.voxel_size * 4.0, self.voxel_size * 8.0]
                o3d_bpa = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
                    work_cloud, o3d.utility.DoubleVector(rad_list)
                )
                if len(o3d_bpa.triangles) > 10:
                    self._transfer_colors(work_cloud, o3d_bpa)
                    v = np.asarray(o3d_bpa.vertices)
                    f = np.asarray(o3d_bpa.triangles)
                    c = np.asarray(o3d_bpa.vertex_colors)
                    rgba = None
                    if len(c) > 0:
                        rgba = np.zeros((len(c), 4), dtype=np.uint8)
                        rgba[:, :3] = np.clip(c * 255, 0, 255).astype(np.uint8)
                        rgba[:, 3] = 255
                    mesh = trimesh.Trimesh(vertices=v, faces=f, vertex_colors=rgba, process=True)
            except Exception:
                mesh = None

        if mesh is None or len(mesh.vertices) == 0:
            try:
                hull = trimesh.convex.convex_hull(pts_clean)
                mesh = hull
                if len(work_cloud.colors) > 0:
                    mean_c = (np.mean(np.asarray(work_cloud.colors), axis=0) * 255).astype(np.uint8)
                    color = np.array([mean_c[0], mean_c[1], mean_c[2], 255], dtype=np.uint8)
                    mesh.visual = trimesh.visual.ColorVisuals(vertex_colors=np.tile(color, (len(mesh.vertices), 1)))
            except Exception:
                bbox = work_cloud.get_oriented_bounding_box()
                box_mesh = trimesh.creation.box(extents=bbox.extent)
                box_mesh.apply_transform(np.vstack([np.column_stack([bbox.R, bbox.center]), [0, 0, 0, 1]]))
                mesh = box_mesh

        if mesh is not None:
            mesh.metadata["name"] = obj_name
        return mesh

    def _transfer_colors(self, cloud: o3d.geometry.PointCloud, mesh: o3d.geometry.TriangleMesh):
        """Vectorized color transfer from point cloud to mesh vertices using cKDTree."""
        colors = np.asarray(cloud.colors)
        verts = np.asarray(mesh.vertices)
        if len(colors) == 0 or len(verts) == 0:
            return
        tree = cKDTree(np.asarray(cloud.points))
        k = min(3, len(colors))
        _, indices = tree.query(verts, k=k)
        if k == 1 or indices.ndim == 1:
            out = colors[indices]
        else:
            out = colors[indices].mean(axis=1)
        out = np.clip(out, 0, 1)
        mesh.vertex_colors = o3d.utility.Vector3dVector(out)

    def reconstruct_all_objects(
        self,
        class_clouds: Dict[str, o3d.geometry.PointCloud],
        keyframe_rgb: np.ndarray,
        masks: Dict[str, np.ndarray],
        precomputed_meshes: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, trimesh.Trimesh]:
        """Reconstructs all dynamically detected objects and the environment from their point clouds or TSDF volumes."""
        objects: Dict[str, trimesh.Trimesh] = {}
        precomputed = precomputed_meshes or {}

        # 1. First adopt precomputed meshes (e.g., TSDF volumetric building reconstructions)
        for name, p_mesh in precomputed.items():
            if p_mesh is None:
                continue
            if isinstance(p_mesh, o3d.geometry.TriangleMesh):
                v = np.asarray(p_mesh.vertices)
                f = np.asarray(p_mesh.triangles)
                c = np.asarray(p_mesh.vertex_colors)
                rgba = None
                if len(c) > 0:
                    rgba = np.zeros((len(c), 4), dtype=np.uint8)
                    rgba[:, :3] = np.clip(c * 255, 0, 255).astype(np.uint8)
                    rgba[:, 3] = 255
                tm = trimesh.Trimesh(vertices=v, faces=f, vertex_colors=rgba, process=True)
            elif isinstance(p_mesh, trimesh.Trimesh):
                tm = p_mesh
            else:
                continue

            if len(tm.vertices) > 0 and len(tm.faces) > 0:
                tm.metadata["name"] = name
                ext = tm.extents
                thickness_ratio = (min(ext) / max(ext)) if max(ext) > 0 else 0.0
                print(f"[RECONSTRUCTOR] Precomputed mesh '{name}': {len(tm.vertices):,} vertices, {len(tm.faces):,} faces, thickness_ratio={thickness_ratio:.3f}")
                objects[name] = tm

        # 2. Reconstruct remaining objects from point clouds
        for name, pcd in class_clouds.items():
            if name in objects:
                continue
            if pcd is None or len(pcd.points) < 6:
                continue

            mesh = self.reconstruct_from_cloud(pcd, name)
            if mesh is not None and len(mesh.vertices) > 0 and len(mesh.faces) > 0:
                ext = mesh.extents
                thickness_ratio = (min(ext) / max(ext)) if max(ext) > 0 else 0.0
                print(f"[RECONSTRUCTOR] Cloud mesh '{name}': {len(mesh.vertices):,} vertices, {len(mesh.faces):,} faces, thickness_ratio={thickness_ratio:.3f}")
                objects[name] = mesh

        if not objects:
            env_pcd = class_clouds.get("Environment")
            if env_pcd is not None and len(env_pcd.points) >= 6:
                mesh = self.reconstruct_from_cloud(env_pcd, "Environment")
                if mesh is not None:
                    objects["Environment"] = mesh

        return objects


ObjectReconstructor = GenericObjectReconstructor

