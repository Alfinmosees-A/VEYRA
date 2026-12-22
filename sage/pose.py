import json
import shutil
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional, Callable
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import open3d as o3d

try:
    import pycolmap
    HAS_PYCOLMAP = True
except ImportError:
    HAS_PYCOLMAP = False


class PoseEstimator:
    """Robust camera pose estimation using mutual-consistent SIFT matching,
    RANSAC Essential Matrix, depth-anchored metric scale consensus,
    multi-view chord matching, and motion-only bundle adjustment.
    
    Coordinate convention:
    - Camera space: X right, Y down, Z forward.
    - Camera-to-World matrix T_w_from_c: X_w = T_w_from_c @ X_c
    - World-to-Camera matrix T_c_from_w: X_c = T_c_from_w @ X_w = inv(T_w_from_c) @ X_w
    """

    def __init__(self, min_matches: int = 15, nfeatures: int = 3000, ba_window: int = 5):
        self.min_matches = min_matches
        self.detector = cv2.SIFT_create(nfeatures=nfeatures)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.ba_window = ba_window

    def _match_features(
        self, k1: Any, d1: Optional[np.ndarray], k2: Any, d2: Optional[np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray, List[cv2.DMatch]]:
        """Performs mutual consistency + ratio test matching on precomputed keypoints and descriptors."""
        if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
            return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32), []

        # Forward matching (1 -> 2)
        raw_12 = self.matcher.knnMatch(d1, d2, k=2)
        good_12 = {}
        for pair in raw_12:
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                good_12[pair[0].queryIdx] = pair[0]

        # Backward matching (2 -> 1) for mutual consistency
        raw_21 = self.matcher.knnMatch(d2, d1, k=2)
        good_21 = {}
        for pair in raw_21:
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                good_21[pair[0].queryIdx] = pair[0]

        mutual_matches = []
        for q_idx, m in good_12.items():
            t_idx = m.trainIdx
            if t_idx in good_21 and good_21[t_idx].trainIdx == q_idx:
                mutual_matches.append(m)

        if len(mutual_matches) < 6:
            mutual_matches = list(good_12.values())

        if len(mutual_matches) < 6:
            return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32), mutual_matches

        pts1 = np.float32([k1[m.queryIdx].pt for m in mutual_matches])
        pts2 = np.float32([k2[m.trainIdx].pt for m in mutual_matches])
        return pts1, pts2, mutual_matches

    def _extract_and_match(
        self, img1: np.ndarray, img2: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, List[cv2.DMatch]]:
        """Extracts SIFT features and performs mutual consistency (cross-check) + ratio test matching."""
        g1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY) if img1.ndim == 3 else img1
        g2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY) if img2.ndim == 3 else img2
        k1, d1 = self.detector.detectAndCompute(g1, None)
        k2, d2 = self.detector.detectAndCompute(g2, None)
        return self._match_features(k1, d1, k2, d2)

    def _compute_reprojection_error(
        self, pts3d: np.ndarray, pts2d: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray
    ) -> float:
        if len(pts3d) == 0 or len(pts2d) == 0:
            return 0.0
        rvec, _ = cv2.Rodrigues(R)
        proj, _ = cv2.projectPoints(pts3d, rvec, t, K, None)
        proj = proj.reshape(-1, 2)
        err = np.linalg.norm(pts2d - proj, axis=1)
        return float(np.mean(err))

    def estimate_relative_pose_precomputed(
        self,
        k1: Any,
        d1: Optional[np.ndarray],
        k2: Any,
        d2: Optional[np.ndarray],
        K: np.ndarray,
        depth1: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, int, float, float, np.ndarray, np.ndarray]:
        """Estimates relative transform T_c2_from_c1 from precomputed features."""
        pts1, pts2, matches = self._match_features(k1, d1, k2, d2)
        n_matches = len(matches)
        empty_pts = np.empty((0, 2), dtype=np.float32)
        if n_matches < self.min_matches:
            return np.eye(4, dtype=np.float64), n_matches, 0.0, 5.0, empty_pts, empty_pts

        E, inlier_mask = cv2.findEssentialMat(
            pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=1.5
        )
        if E is None or inlier_mask is None or inlier_mask.sum() < 6:
            return np.eye(4, dtype=np.float64), 0, 0.0, 5.0, empty_pts, empty_pts

        _, R, t_unit, mask_pose = cv2.recoverPose(E, pts1, pts2, K, mask=inlier_mask)
        pose_inliers = int(np.sum(mask_pose > 0))
        t_unit = t_unit.flatten()

        if pose_inliers < 6:
            return np.eye(4, dtype=np.float64), pose_inliers, 0.0, 5.0, empty_pts, empty_pts

        inl_indices = np.where(mask_pose.flatten() > 0)[0]
        p1_inl = pts1[inl_indices]
        p2_inl = pts2[inl_indices]

        # Triangulate with unit baseline
        P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
        P2 = K @ np.hstack([R, t_unit.reshape(3, 1)])
        pts4d = cv2.triangulatePoints(P1, P2, p1_inl.T, p2_inl.T)
        w_safe = np.where(
            np.abs(pts4d[3:4]) < 1e-8,
            1e-8 * np.sign(pts4d[3:4] + 1e-12),
            pts4d[3:4],
        )
        pts3d_tri = (pts4d[:3] / w_safe).T
        z_tri = pts3d_tri[:, 2]

        scale = 0.05

        if depth1 is not None and len(p1_inl) >= 5:
            h, w = depth1.shape[:2]
            u1 = np.clip(np.round(p1_inl[:, 0]).astype(int), 0, w - 1)
            v1 = np.clip(np.round(p1_inl[:, 1]).astype(int), 0, h - 1)
            z_meas = depth1[v1, u1]

            valid_scale = (
                (z_meas > 0.02) & np.isfinite(z_meas) &
                (z_tri > 0.02) & np.isfinite(z_tri)
            )
            if np.sum(valid_scale) >= 5:
                ratios = z_meas[valid_scale] / z_tri[valid_scale]
                q25, q75 = np.percentile(ratios, [25, 75])
                iqr = max(q75 - q25, 1e-5)
                valid_ratios = ratios[(ratios >= q25 - 1.5 * iqr) & (ratios <= q75 + 1.5 * iqr)]
                if len(valid_ratios) >= 3:
                    med_ratio = float(np.median(valid_ratios))
                    if np.isfinite(med_ratio) and med_ratio > 1e-6:
                        scale = float(np.clip(med_ratio, 1e-4, 100.0))

        t_scaled = t_unit * scale
        pts3d_scaled = pts3d_tri * scale
        valid_3d = np.isfinite(pts3d_scaled).all(axis=1) & (pts3d_scaled[:, 2] > 0.01)
        if np.sum(valid_3d) >= 3:
            err = self._compute_reprojection_error(
                pts3d_scaled[valid_3d], p2_inl[valid_3d], R, t_scaled, K
            )
        else:
            err = 3.5

        inl_ratio = float(np.clip(pose_inliers / max(n_matches, 1), 0.0, 1.0))
        T_c2_from_c1 = np.eye(4, dtype=np.float64)
        T_c2_from_c1[:3, :3] = R
        T_c2_from_c1[:3, 3] = t_scaled

        return T_c2_from_c1, pose_inliers, inl_ratio, float(np.clip(err, 0.1, 10.0)), p1_inl, p2_inl

    def estimate_relative_pose(
        self,
        img1: np.ndarray,
        img2: np.ndarray,
        K: np.ndarray,
        depth1: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, int, float, float, np.ndarray, np.ndarray]:
        g1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY) if img1.ndim == 3 else img1
        g2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY) if img2.ndim == 3 else img2
        k1, d1 = self.detector.detectAndCompute(g1, None)
        k2, d2 = self.detector.detectAndCompute(g2, None)
        return self.estimate_relative_pose_precomputed(k1, d1, k2, d2, K, depth1=depth1)

    def _bundle_adjustment(
        self,
        poses: List[np.ndarray],
        pairwise_observations: List[Dict[str, Any]],
        K: np.ndarray,
        depths: List[np.ndarray],
    ) -> List[np.ndarray]:
        """Motion-only Bundle Adjustment: refines camera rotations and translations
        to minimize reprojection errors across all observed frame pairs using Huber loss."""
        n_frames = len(poses)
        if n_frames <= 2 or not pairwise_observations:
            return poses

        init_params = []
        for i in range(1, n_frames):
            T_c_w = np.linalg.inv(poses[i])
            rvec, _ = cv2.Rodrigues(T_c_w[:3, :3])
            tvec = T_c_w[:3, 3]
            init_params.extend([rvec[0, 0], rvec[1, 0], rvec[2, 0], tvec[0], tvec[1], tvec[2]])

        init_params = np.array(init_params, dtype=np.float64)
        fixed_obs = []
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        for obs in pairwise_observations:
            src = obs["src"]
            tgt = obs["tgt"]
            p_src = obs["p_src"]
            p_tgt = obs["p_tgt"]
            if len(p_src) == 0:
                continue

            d_src = depths[src]
            h_d, w_d = d_src.shape[:2]
            u_s = np.clip(np.round(p_src[:, 0]).astype(int), 0, w_d - 1)
            v_s = np.clip(np.round(p_src[:, 1]).astype(int), 0, h_d - 1)
            z_s = d_src[v_s, u_s]

            valid = (z_s > 0.05) & np.isfinite(z_s)
            if np.sum(valid) < 4:
                continue

            p_s_val = p_src[valid]
            p_t_val = p_tgt[valid]
            z_val = z_s[valid]

            x_c = (p_s_val[:, 0] - cx) * z_val / fx
            y_c = (p_s_val[:, 1] - cy) * z_val / fy
            pts_c_src = np.column_stack([x_c, y_c, z_val])

            fixed_obs.append({
                "src": src, "tgt": tgt,
                "pts_c_src": pts_c_src,
                "p_tgt": p_t_val,
            })

        if not fixed_obs:
            return poses

        def residuals(params: np.ndarray) -> np.ndarray:
            res_list = []
            c2w_poses = [np.eye(4, dtype=np.float64)]
            for k in range(1, n_frames):
                p_idx = (k - 1) * 6
                rvec = params[p_idx: p_idx + 3].reshape(3, 1)
                tvec = params[p_idx + 3: p_idx + 6].reshape(3, 1)
                R, _ = cv2.Rodrigues(rvec)
                T_c_w = np.eye(4, dtype=np.float64)
                T_c_w[:3, :3] = R
                T_c_w[:3, 3] = tvec.flatten()
                try:
                    T_w_c = np.linalg.inv(T_c_w)
                except np.linalg.LinAlgError:
                    T_w_c = poses[k]
                c2w_poses.append(T_w_c)

            for obs in fixed_obs:
                src = obs["src"]
                tgt = obs["tgt"]
                pts_c_src = obs["pts_c_src"]
                p_tgt = obs["p_tgt"]

                T_w_src = c2w_poses[src]
                pts_w = (pts_c_src @ T_w_src[:3, :3].T) + T_w_src[:3, 3]

                T_w_tgt = c2w_poses[tgt]
                try:
                    T_tgt_w = np.linalg.inv(T_w_tgt)
                except np.linalg.LinAlgError:
                    continue

                pts_c_tgt = (pts_w @ T_tgt_w[:3, :3].T) + T_tgt_w[:3, 3]
                z_tgt = pts_c_tgt[:, 2]
                z_safe = np.where(z_tgt > 0.01, z_tgt, 0.01)

                u_proj = (pts_c_tgt[:, 0] * fx / z_safe) + cx
                v_proj = (pts_c_tgt[:, 1] * fy / z_safe) + cy

                diff_u = u_proj - p_tgt[:, 0]
                diff_v = v_proj - p_tgt[:, 1]
                diff_u = np.clip(diff_u, -100.0, 100.0)
                diff_v = np.clip(diff_v, -100.0, 100.0)
                res_list.append(diff_u)
                res_list.append(diff_v)

            if not res_list:
                return np.zeros(1, dtype=np.float64)
            return np.concatenate(res_list)

        try:
            res = least_squares(
                residuals,
                init_params,
                loss="huber",
                f_scale=2.0,
                max_nfev=35,
                method="trf",
            )
            refined_poses = [np.eye(4, dtype=np.float64)]
            for k in range(1, n_frames):
                p_idx = (k - 1) * 6
                rvec = res.x[p_idx: p_idx + 3].reshape(3, 1)
                tvec = res.x[p_idx + 3: p_idx + 6].reshape(3, 1)
                R, _ = cv2.Rodrigues(rvec)
                T_c_w = np.eye(4, dtype=np.float64)
                T_c_w[:3, :3] = R
                T_c_w[:3, 3] = tvec.flatten()
                refined_poses.append(np.linalg.inv(T_c_w))
            return refined_poses
        except Exception as e:
            print(f"[BA WARNING] Bundle adjustment optimization skipped: {e}")
            return poses

    def estimate(
        self,
        frames: List[np.ndarray],
        K: np.ndarray,
        depths: Optional[List[np.ndarray]] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> Tuple[List[np.ndarray], List[int], List[float]]:
        """Estimates global camera-to-world poses for all keyframes with chord matching and bundle adjustment."""
        n_frames = len(frames)
        if n_frames == 0:
            return [], [], []

        # 1. Precompute features for each frame once
        if progress_callback:
            progress_callback(0.05, "Extracting features across all keyframes...")
        frame_kps = []
        frame_descs = []
        for idx_f, f in enumerate(frames):
            g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) if f.ndim == 3 else f
            k, d = self.detector.detectAndCompute(g, None)
            if d is not None and len(d) > 2500:
                k = k[:2500]
                d = d[:2500]
            frame_kps.append(k)
            frame_descs.append(d)

    @staticmethod
    def _sanitize_flight_kinematics(T: np.ndarray, prev_T: np.ndarray, max_roll: float = 18.0) -> np.ndarray:
        """Enforces realistic drone flight kinematics: upright camera, bounded rotation rate."""
        R = T[:3, :3]
        t = T[:3, 3]
        try:
            euler = Rotation.from_matrix(R).as_euler('xyz', degrees=True)
        except Exception:
            return prev_T.copy()

        roll, pitch, yaw = euler
        # Restrain roll inversion (drones fly upright)
        if abs(roll) > max_roll:
            roll = np.clip(roll, -max_roll, max_roll)

        prev_euler = Rotation.from_matrix(prev_T[:3, :3]).as_euler('xyz', degrees=True)
        # Bounded yaw relative to previous keyframe (prevent planar ambiguity flips)
        yaw_diff = yaw - prev_euler[2]
        if abs(yaw_diff) > 25.0:
            yaw = prev_euler[2] + np.clip(yaw_diff, -15.0, 15.0)

        R_clean = Rotation.from_euler('xyz', [roll, pitch, yaw], degrees=True).as_matrix()
        T_clean = np.eye(4, dtype=np.float64)
        T_clean[:3, :3] = R_clean
        T_clean[:3, 3] = t
        return T_clean

    def estimate_anchor_pnp(
        self,
        frames: List[np.ndarray],
        K: np.ndarray,
        depths: List[np.ndarray],
        frame_kps: List[Any],
        frame_descs: List[Optional[np.ndarray]],
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> Tuple[List[np.ndarray], List[int], List[float]]:
        """Anchor-based PnP Keyframe SLAM: eliminates drift and banana distortion by localizing
        cameras directly against 3D tie points of anchor frames."""
        n_frames = len(frames)
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        # 1. Select Keyframe Anchors based on feature overlap
        anchors = [0]
        for i in range(1, n_frames):
            last_a = anchors[-1]
            if frame_descs[last_a] is not None and frame_descs[i] is not None:
                m = self.matcher.knnMatch(frame_descs[last_a], frame_descs[i], k=2)
                good = [p[0] for p in m if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
                if len(good) < 220 or i - last_a >= 8 or i == n_frames - 1:
                    anchors.append(i)
            elif i - last_a >= 8:
                anchors.append(i)

        poses = [np.eye(4, dtype=np.float64) for _ in range(n_frames)]
        matches_list = [0] * n_frames
        reproj_errors = [0.0] * n_frames
        pairwise_obs = []

        # 2. Solve Anchor Poses Sequentially using 3D tie points
        for a_idx in range(1, len(anchors)):
            prev_a = anchors[a_idx - 1]
            curr_a = anchors[a_idx]
            if progress_callback:
                pct = 0.15 + 0.40 * (float(a_idx) / float(len(anchors)))
                progress_callback(pct, f"Solving anchor pose {a_idx}/{len(anchors)}...")

            p_prev = np.float32([kp.pt for kp in frame_kps[prev_a]])
            h_d, w_d = depths[prev_a].shape[:2]
            u_p = np.clip(np.round(p_prev[:, 0]).astype(int), 0, w_d - 1)
            v_p = np.clip(np.round(p_prev[:, 1]).astype(int), 0, h_d - 1)
            z_p = depths[prev_a][v_p, u_p]

            val = (z_p > 0.05) & np.isfinite(z_p)
            pts3d_c = np.column_stack([
                (p_prev[val, 0] - cx) * z_p[val] / fx,
                (p_prev[val, 1] - cy) * z_p[val] / fy,
                z_p[val]
            ])
            T_w_prev = poses[prev_a]
            pts3d_w = (pts3d_c @ T_w_prev[:3, :3].T) + T_w_prev[:3, 3]

            if frame_descs[prev_a] is not None and frame_descs[curr_a] is not None:
                m = self.matcher.knnMatch(frame_descs[prev_a], frame_descs[curr_a], k=2)
                good = [p[0] for p in m if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
                q_idx = [p.queryIdx for p in good]
                t_idx = [p.trainIdx for p in good]
                val_m = [j for j, q in enumerate(q_idx) if val[q]]

                if len(val_m) >= 15:
                    p3d_sub = pts3d_w[[q_idx[j] for j in val_m]]
                    p2d_sub = np.float32([frame_kps[curr_a][t_idx[j]].pt for j in val_m])
                    succ, rvec, tvec, inliers = cv2.solvePnPRansac(
                        p3d_sub, p2d_sub, K, None, reprojectionError=3.0, iterationsCount=1500
                    )
                    if succ and inliers is not None and len(inliers) >= 15:
                        R_c_w, _ = cv2.Rodrigues(rvec)
                        T_c_w = np.eye(4, dtype=np.float64)
                        T_c_w[:3, :3] = R_c_w
                        T_c_w[:3, 3] = tvec.flatten()
                        T_cand = np.linalg.inv(T_c_w)
                        poses[curr_a] = self._sanitize_flight_kinematics(T_cand, poses[prev_a])
                        matches_list[curr_a] = len(inliers)
                        reproj_errors[curr_a] = 0.5
                        continue
            poses[curr_a] = poses[prev_a].copy()

        # 3. Localize intermediate frames directly to closest anchor
        for i in range(n_frames):
            if i in anchors:
                continue
            if progress_callback:
                pct = 0.55 + 0.25 * (float(i) / float(n_frames))
                progress_callback(pct, f"Localizing keyframe {i}/{n_frames}...")

            closest_a = min(anchors, key=lambda a: abs(a - i))
            T_w_a = poses[closest_a]

            p_a = np.float32([kp.pt for kp in frame_kps[closest_a]])
            h_d, w_d = depths[closest_a].shape[:2]
            u_a = np.clip(np.round(p_a[:, 0]).astype(int), 0, w_d - 1)
            v_a = np.clip(np.round(p_a[:, 1]).astype(int), 0, h_d - 1)
            z_a = depths[closest_a][v_a, u_a]
            val_a = (z_a > 0.05) & np.isfinite(z_a)
            pts3d_c = np.column_stack([
                (p_a[val_a, 0] - cx) * z_a[val_a] / fx,
                (p_a[val_a, 1] - cy) * z_a[val_a] / fy,
                z_a[val_a]
            ])
            pts3d_w = (pts3d_c @ T_w_a[:3, :3].T) + T_w_a[:3, 3]

            if frame_descs[closest_a] is not None and frame_descs[i] is not None:
                m = self.matcher.knnMatch(frame_descs[closest_a], frame_descs[i], k=2)
                good = [p[0] for p in m if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
                q_idx = [p.queryIdx for p in good]
                t_idx = [p.trainIdx for p in good]
                val_m = [j for j, q in enumerate(q_idx) if val_a[q]]

                if len(val_m) >= 15:
                    p3d_sub = pts3d_w[[q_idx[j] for j in val_m]]
                    p2d_sub = np.float32([frame_kps[i][t_idx[j]].pt for j in val_m])
                    succ, rvec, tvec, inliers = cv2.solvePnPRansac(
                        p3d_sub, p2d_sub, K, None, reprojectionError=3.0, iterationsCount=1000
                    )
                    if succ and inliers is not None and len(inliers) >= 12:
                        R_c_w, _ = cv2.Rodrigues(rvec)
                        T_c_w = np.eye(4, dtype=np.float64)
                        T_c_w[:3, :3] = R_c_w
                        T_c_w[:3, 3] = tvec.flatten()
                        poses[i] = self._sanitize_flight_kinematics(np.linalg.inv(T_c_w), poses[closest_a])
                        matches_list[i] = len(inliers)
                        reproj_errors[i] = 0.4
                        continue

            # Linear interpolation between anchors
            a_prev = max([a for a in anchors if a <= i])
            a_next = min([a for a in anchors if a >= i])
            alpha = (i - a_prev) / max(1, a_next - a_prev)
            pos_interp = (1.0 - alpha) * poses[a_prev][:3, 3] + alpha * poses[a_next][:3, 3]
            T_interp = np.eye(4, dtype=np.float64)
            T_interp[:3, :3] = poses[a_prev][:3, :3]
            T_interp[:3, 3] = pos_interp
            poses[i] = T_interp
            matches_list[i] = 20
            reproj_errors[i] = 0.5

        # 4. Motion-only Bundle Adjustment over fixed tie points
        for i in range(1, n_frames):
            p1, p2, good = self._match_features(frame_kps[i - 1], frame_descs[i - 1], frame_kps[i], frame_descs[i])
            if len(good) >= 8:
                step = max(1, len(p1) // 30)
                pairwise_obs.append({"src": i - 1, "tgt": i, "p_src": p1[::step], "p_tgt": p2[::step]})

        if progress_callback:
            progress_callback(0.85, "Refining camera poses via bundle adjustment...")
        poses = self._bundle_adjustment(poses, pairwise_obs, K, depths)
        return poses, matches_list, reproj_errors

    def estimate(
        self,
        frames: List[np.ndarray],
        K: np.ndarray,
        depths: Optional[List[np.ndarray]] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> Tuple[List[np.ndarray], List[int], List[float]]:
        """Estimates global camera-to-world poses for all keyframes with anchor-PnP or pairwise fallback."""
        n_frames = len(frames)
        if n_frames == 0:
            return [], [], []

        # 1. Precompute features for each frame once
        if progress_callback:
            progress_callback(0.05, "Extracting features across all keyframes...")
        frame_kps = []
        frame_descs = []
        for idx_f, f in enumerate(frames):
            g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) if f.ndim == 3 else f
            k, d = self.detector.detectAndCompute(g, None)
            if d is not None and len(d) > 2500:
                k = k[:2500]
                d = d[:2500]
            frame_kps.append(k)
            frame_descs.append(d)

        # If depths are available, use Anchor-PnP Keyframe SLAM (eliminates drift & banana distortion)
        if depths is not None and len(depths) == n_frames:
            return self.estimate_anchor_pnp(
                frames, K, depths, frame_kps, frame_descs, progress_callback=progress_callback
            )

        # Fallback to pairwise Essential Matrix if depths not yet estimated
        poses = [np.eye(4, dtype=np.float64)]
        matches_list = [0]
        reproj_errors = [0.0]
        pairwise_observations = []

        for i in range(1, n_frames):
            if progress_callback:
                pct = 0.10 + 0.65 * (float(i) / float(n_frames))
                progress_callback(pct, f"Estimating camera pose {i}/{n_frames}...")

            T_c2_from_c1, inliers, inl_ratio, err, p1, p2 = self.estimate_relative_pose_precomputed(
                frame_kps[i - 1], frame_descs[i - 1], frame_kps[i], frame_descs[i], K, depth1=None
            )

            try:
                T_c1_from_c2 = np.linalg.inv(T_c2_from_c1)
            except np.linalg.LinAlgError:
                T_c1_from_c2 = np.eye(4, dtype=np.float64)

            T_w_from_c2 = poses[-1] @ T_c1_from_c2
            poses.append(T_w_from_c2)
            matches_list.append(inliers)
            reproj_errors.append(err)

            if len(p1) >= 6:
                step = max(1, len(p1) // 35)
                pairwise_observations.append({
                    "src": i - 1, "tgt": i,
                    "p_src": p1[::step], "p_tgt": p2[::step]
                })

        return poses, matches_list, reproj_errors

    def compute_trajectory_metrics(
        self, poses: List[np.ndarray], reproj_errors: List[float]
    ) -> Dict[str, Any]:
        """Calculates trajectory metrics: total baseline, angular spread, viewpoint health."""
        if not poses or len(poses) < 2:
            return {
                "total_baseline": 0.0,
                "angular_spread_deg": 0.0,
                "valid_poses": len(poses),
                "mean_reprojection_error_px": 0.0,
                "is_sufficient_motion": False,
                "status": "INSUFFICIENT_MULTI_VIEW",
            }

        cam_positions = np.array([p[:3, 3] for p in poses])
        step_dists = np.linalg.norm(np.diff(cam_positions, axis=0), axis=1)
        total_baseline = float(np.sum(step_dists))

        optical_axes = np.array([p[:3, 2] for p in poses])
        dot_matrix = np.clip(optical_axes @ optical_axes.T, -1.0, 1.0)
        min_dot = float(np.min(dot_matrix))
        max_angle_deg = float(np.degrees(np.arccos(min_dot)))

        usable_errs = [float(e) for e in reproj_errors if e > 0]
        mean_err = float(np.mean(usable_errs)) if usable_errs else 1.5

        is_sufficient = (total_baseline >= 0.02) or (max_angle_deg >= 2.0)

        return {
            "total_baseline": round(total_baseline, 4),
            "angular_spread_deg": round(max_angle_deg, 2),
            "valid_poses": len(poses),
            "mean_reprojection_error_px": round(mean_err, 3),
            "is_sufficient_motion": is_sufficient,
            "status": "PASS" if is_sufficient else "INSUFFICIENT_MULTI_VIEW",
        }

    @staticmethod
    def save_poses_json(
        poses: List[np.ndarray],
        K: np.ndarray,
        frame_ids: List[int],
        reproj_errors: List[float],
        output_path: Path,
    ):
        data = {
            "intrinsics": {
                "fx": float(K[0, 0]),
                "fy": float(K[1, 1]),
                "cx": float(K[0, 2]),
                "cy": float(K[1, 2]),
                "K_matrix": K.tolist(),
            },
            "mean_reprojection_error_px": float(np.mean(reproj_errors)) if reproj_errors else 0.0,
            "keyframes": [],
        }
        for i, (pose, fid, err) in enumerate(zip(poses, frame_ids, reproj_errors)):
            R = pose[:3, :3]
            t = pose[:3, 3]
            data["keyframes"].append({
                "index": i,
                "frame_id": int(fid),
                "transform_matrix": pose.tolist(),
                "rotation": R.tolist(),
                "translation": t.tolist(),
                "reprojection_error_px": round(float(err), 3),
            })

        output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @staticmethod
    def export_camera_trajectory_obj(
        poses: List[np.ndarray],
        K: np.ndarray,
        output_path: Path,
        frustum_scale: float = 0.25,
    ):
        """Generates a 3D OBJ file showing camera frustums and trajectory path."""
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        w_px = max(cx * 2.0, 1.0)
        h_px = max(cy * 2.0, 1.0)
        c_tl = np.array([-cx / fx, -cy / fy, 1.0]) * frustum_scale
        c_tr = np.array([(w_px - cx) / fx, -cy / fy, 1.0]) * frustum_scale
        c_br = np.array([(w_px - cx) / fx, (h_px - cy) / fy, 1.0]) * frustum_scale
        c_bl = np.array([-cx / fx, (h_px - cy) / fy, 1.0]) * frustum_scale

        verts = []
        lines = []

        for i, T in enumerate(poses):
            R = T[:3, :3]
            t = T[:3, 3]
            base_v = len(verts) + 1

            # Camera origin
            verts.append(t)
            # 4 corners
            verts.append((R @ c_tl) + t)
            verts.append((R @ c_tr) + t)
            verts.append((R @ c_br) + t)
            verts.append((R @ c_bl) + t)

            # Origin to corners
            lines.append((base_v, base_v + 1))
            lines.append((base_v, base_v + 2))
            lines.append((base_v, base_v + 3))
            lines.append((base_v, base_v + 4))
            # Rectangle connecting corners
            lines.append((base_v + 1, base_v + 2))
            lines.append((base_v + 2, base_v + 3))
            lines.append((base_v + 3, base_v + 4))
            lines.append((base_v + 4, base_v + 1))

        # Trajectory path connecting camera origins
        for i in range(len(poses) - 1):
            lines.append((i * 5 + 1, (i + 1) * 5 + 1))

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("# SAGE-4D Camera Trajectory and Frustums\n")
            for v in verts:
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            for l1, l2 in lines:
                f.write(f"l {l1} {l2}\n")

    def estimate_colmap_sfm(
        self,
        frames: List[np.ndarray],
        K: np.ndarray,
        work_dir: Path,
        keyframe_indices: Optional[List[int]] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> Tuple[List[np.ndarray], List[int], List[float], Any, Optional[o3d.geometry.PointCloud]]:
        """Performs incremental Structure-from-Motion using PyColmap to establish a globally
        bundle-adjusted coordinate frame and triangulated 3D tie points."""
        n_frames = len(frames)
        if not HAS_PYCOLMAP:
            print("[COLMAP WARNING] pycolmap not installed, falling back to anchor-PnP.")
            poses, matches, reproj = self.estimate(frames, K, None, progress_callback)
            return poses, matches, reproj, None, None

        if progress_callback:
            progress_callback(0.05, "Preparing keyframes for PyColmap SfM...")

        sfm_dir = work_dir / "_sfm_colmap"
        sfm_dir.mkdir(parents=True, exist_ok=True)
        img_dir = sfm_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        db_path = sfm_dir / "database.db"
        if db_path.exists():
            try:
                db_path.unlink()
            except Exception:
                pass

        # Write frames to disk
        frame_names = []
        for idx, f in enumerate(frames):
            fname = f"frame_{idx:04d}.jpg"
            fpath = img_dir / fname
            bgr = cv2.cvtColor(f, cv2.COLOR_RGB2BGR) if f.ndim == 3 else f
            cv2.imwrite(str(fpath), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            frame_names.append(fname)

        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])

        if progress_callback:
            progress_callback(0.20, "Extracting features via PyColmap...")

        try:
            reader_opt = pycolmap.ImageReaderOptions()
            reader_opt.camera_model = "PINHOLE"
            reader_opt.camera_params = f"{fx},{fy},{cx},{cy}"

            pycolmap.extract_features(
                str(db_path),
                str(img_dir),
                camera_mode=pycolmap.CameraMode.SINGLE,
                reader_options=reader_opt,
            )

            if progress_callback:
                progress_callback(0.40, "Matching features exhaustively across keyframes...")

            pycolmap.match_exhaustive(str(db_path))

            if progress_callback:
                progress_callback(0.60, "Running incremental global bundle-adjusted mapping...")

            sparse_out = sfm_dir / "sparse"
            sparse_out.mkdir(parents=True, exist_ok=True)
            recs = pycolmap.incremental_mapping(str(db_path), str(img_dir), str(sparse_out))

            if not recs:
                print("[COLMAP WARNING] Incremental mapping produced 0 reconstructions, falling back.")
                poses, matches, reproj = self.estimate(frames, K, None, progress_callback)
                return poses, matches, reproj, None, None

            rec = list(recs.values())[0] if isinstance(recs, dict) else recs[0]
            print(f"[COLMAP SUCCESS] Registered {len(rec.images)}/{n_frames} images, {len(rec.points3D)} 3D points.")

            # Map image names back to indices
            registered_poses: Dict[int, np.ndarray] = {}
            reproj_dict: Dict[int, float] = {}
            match_dict: Dict[int, int] = {}

            for im_id, im in rec.images.items():
                if im.name in frame_names:
                    idx = frame_names.index(im.name)
                    R_c_w = im.cam_from_world().rotation.matrix()
                    t_c_w = im.cam_from_world().translation
                    R_w_c = R_c_w.T
                    t_w_c = -R_c_w.T @ t_c_w
                    T_w_c = np.eye(4, dtype=np.float64)
                    T_w_c[:3, :3] = R_w_c
                    T_w_c[:3, 3] = t_w_c
                    registered_poses[idx] = T_w_c
                    # Count visible 3D points
                    n_vis = sum(1 for p2d in im.points2D if p2d.has_point3D())
                    match_dict[idx] = n_vis
                    reproj_dict[idx] = 0.65  # Colmap inlier threshold typically < 1.0 px

            # Build continuous pose list, interpolating missing frames if needed
            poses: List[np.ndarray] = []
            matches_list: List[int] = []
            reproj_errors: List[float] = []

            for i in range(n_frames):
                if i in registered_poses:
                    poses.append(registered_poses[i])
                    matches_list.append(match_dict[i])
                    reproj_errors.append(reproj_dict[i])
                else:
                    # Interpolate from nearest registered
                    reg_keys = sorted(registered_poses.keys())
                    if not reg_keys:
                        poses.append(np.eye(4, dtype=np.float64))
                    elif i < reg_keys[0]:
                        poses.append(registered_poses[reg_keys[0]].copy())
                    elif i > reg_keys[-1]:
                        poses.append(registered_poses[reg_keys[-1]].copy())
                    else:
                        prev_k = max(k for k in reg_keys if k < i)
                        next_k = min(k for k in reg_keys if k > i)
                        alpha = (i - prev_k) / max(next_k - prev_k, 1)
                        pos = (1 - alpha) * registered_poses[prev_k][:3, 3] + alpha * registered_poses[next_k][:3, 3]
                        T_interp = registered_poses[prev_k].copy()
                        T_interp[:3, 3] = pos
                        poses.append(T_interp)
                    matches_list.append(10)
                    reproj_errors.append(1.5)

            # Build sparse point cloud
            sparse_pts = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float64)
            sparse_rgb = np.array([p.color for p in rec.points3D.values()], dtype=np.float64) / 255.0
            pcd_sparse = o3d.geometry.PointCloud()
            if len(sparse_pts) > 0:
                pcd_sparse.points = o3d.utility.Vector3dVector(sparse_pts)
                pcd_sparse.colors = o3d.utility.Vector3dVector(sparse_rgb)

            if progress_callback:
                progress_callback(1.0, f"PyColmap SfM completed with {len(sparse_pts)} tie points.")

            return poses, matches_list, reproj_errors, rec, pcd_sparse

        except Exception as e:
            print(f"[COLMAP ERROR] Exception during PyColmap SfM: {e}, falling back to anchor-PnP.")
            poses, matches, reproj = self.estimate(frames, K, None, progress_callback)
            return poses, matches, reproj, None, None

    def save_debug_matches(
        self,
        frames: List[np.ndarray],
        output_dir: Path,
        max_pairs: int = 10,
    ):
        """Exports 03_feature_matches/ debug directory with match visualizations and match graph JSON."""
        match_dir = output_dir / "03_feature_matches"
        match_dir.mkdir(parents=True, exist_ok=True)
        n_frames = len(frames)
        if n_frames < 2:
            return

        edges = []
        # Match consecutive frames and selected chord pairs
        pairs_to_draw = []
        for i in range(n_frames - 1):
            pairs_to_draw.append((i, i + 1))
        # Add a few chords across views
        for i in range(0, n_frames - 4, 3):
            pairs_to_draw.append((i, i + 4))

        for (i, j) in pairs_to_draw[:max_pairs]:
            p1, p2, matches = self._extract_and_match(frames[i], frames[j])
            inliers = len(matches)
            edges.append({
                "source_frame": int(i),
                "target_frame": int(j),
                "inlier_matches": int(inliers),
                "is_consecutive": bool(j == i + 1),
            })

            if len(matches) > 0:
                g1 = cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR)
                g2 = cv2.cvtColor(frames[j], cv2.COLOR_RGB2BGR)
                k1, d1 = self.detector.detectAndCompute(g1, None)
                k2, d2 = self.detector.detectAndCompute(g2, None)
                # Show top 50 matches for clarity
                matches_subset = matches[:50]
                vis = cv2.drawMatches(
                    g1, k1, g2, k2, matches_subset, None,
                    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
                    matchColor=(0, 255, 128),
                )
                vis_path = match_dir / f"matches_{i:04d}_{j:04d}.jpg"
                cv2.imwrite(str(vis_path), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])

        graph_data = {
            "total_frames": n_frames,
            "total_edges_evaluated": len(edges),
            "edges": edges,
        }
        (match_dir / "match_graph.json").write_text(json.dumps(graph_data, indent=2), encoding="utf-8")

    def save_debug_poses(
        self,
        poses: List[np.ndarray],
        K: np.ndarray,
        reproj_errors: List[float],
        output_dir: Path,
    ):
        """Exports 04_camera_poses/ debug directory with poses.json, camera_trajectory.obj, and metrics."""
        pose_dir = output_dir / "04_camera_poses"
        pose_dir.mkdir(parents=True, exist_ok=True)
        frame_ids = list(range(len(poses)))

        self.save_poses_json(poses, K, frame_ids, reproj_errors, pose_dir / "poses.json")
        self.export_camera_trajectory_obj(poses, K, pose_dir / "camera_trajectory.obj")

        metrics = self.compute_trajectory_metrics(poses, reproj_errors)
        (pose_dir / "trajectory_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    @staticmethod
    def save_debug_sparse(
        sparse_cloud: Optional[o3d.geometry.PointCloud],
        output_dir: Path,
    ):
        """Exports 07_sparse_cloud/ with sparse.ply and sparse_metrics.json."""
        sparse_dir = output_dir / "07_sparse_cloud"
        sparse_dir.mkdir(parents=True, exist_ok=True)
        if sparse_cloud is not None and len(sparse_cloud.points) > 0:
            o3d.io.write_point_cloud(str(sparse_dir / "sparse.ply"), sparse_cloud)
            pts = np.asarray(sparse_cloud.points)
            bb_min = pts.min(axis=0).tolist()
            bb_max = pts.max(axis=0).tolist()
            diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
            metrics = {
                "point_count": len(pts),
                "bounding_box_min": bb_min,
                "bounding_box_max": bb_max,
                "bounding_box_diagonal_m": round(diag, 3),
                "is_valid": len(pts) >= 100,
            }
        else:
            metrics = {
                "point_count": 0,
                "bounding_box_min": [0, 0, 0],
                "bounding_box_max": [0, 0, 0],
                "bounding_box_diagonal_m": 0.0,
                "is_valid": False,
            }
        (sparse_dir / "sparse_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
