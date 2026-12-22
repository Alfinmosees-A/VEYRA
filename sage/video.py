from pathlib import Path
import cv2
import numpy as np


class VideoReader:
    """Intelligent keyframe selector with blur filtering, optical flow parallax assessment,
    and overlap estimation for 3D reconstruction."""

    def __init__(
        self,
        max_side: int = 1280,
        max_frames: int = 60,
        min_blur_var: float = 35.0,
        fov_degrees: float = 60.0,
        overlap_target: float = 0.70,
    ):
        self.max_side = max_side
        self.max_frames = max_frames
        self.min_blur_var = min_blur_var
        self.fov_degrees = fov_degrees
        self.overlap_target = overlap_target
        # Metadata storage for diagnostics
        self.blur_scores: list[float] = []
        self.overlap_scores: list[float] = []
        self.feature_counts: list[int] = []

    def _resize(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        if max(h, w) <= self.max_side:
            return img
        s = self.max_side / float(max(h, w))
        nw = max(1, int(round(w * s)))
        nh = max(1, int(round(h * s)))
        return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)

    @staticmethod
    def compute_blur_score(gray: np.ndarray) -> float:
        """Laplacian variance measure for frame sharpness."""
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    @staticmethod
    def _estimate_flow_and_overlap(
        prev_small: np.ndarray, curr_small: np.ndarray
    ) -> tuple[float, float]:
        """Estimate average optical flow magnitude and visual overlap percentage on downscaled gray frames."""
        flow = cv2.calcOpticalFlowFarneback(
            prev_small,
            curr_small,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=2,
            poly_n=5,
            poly_sigma=1.1,
            flags=0,
        )
        mag = np.linalg.norm(flow, axis=2)
        mean_mag = float(np.mean(mag))

        # Approximate visual overlap by fraction of pixels displaced within frame boundaries
        h, w = prev_small.shape
        y_coords, x_coords = np.mgrid[0:h, 0:w]
        warped_x = x_coords + flow[:, :, 0]
        warped_y = y_coords + flow[:, :, 1]
        valid_mask = (
            (warped_x >= 0)
            & (warped_x < w)
            & (warped_y >= 0)
            & (warped_y < h)
        )
        overlap = float(np.count_nonzero(valid_mask)) / float(h * w)
        return mean_mag, overlap

    def read(self, path: Path):
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {path}")

        total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)

        raw_frames: list[np.ndarray] = []
        raw_ids: list[int] = []
        raw_blurs: list[float] = []

        # Read candidate frames with initial uniform stride
        step = max(1, int(total_frames // (self.max_frames * 4)))
        idx = 0
        while True:
            ret, bgr = cap.read()
            if not ret:
                break
            if idx % step == 0:
                resized_bgr = self._resize(bgr)
                gray = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2GRAY)
                bvar = self.compute_blur_score(gray)
                raw_frames.append(cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB))
                raw_ids.append(idx)
                raw_blurs.append(bvar)
            idx += 1
        cap.release()

        if len(raw_frames) < 2:
            raise RuntimeError("Video contains fewer than two readable frames.")

        # Adaptive blur thresholding: drop severely blurred frames
        median_blur = float(np.median(raw_blurs))
        blur_thresh = max(self.min_blur_var, median_blur * 0.35)

        sharp_frames = []
        sharp_ids = []
        sharp_blurs = []
        for f, fid, bscore in zip(raw_frames, raw_ids, raw_blurs):
            if bscore >= blur_thresh:
                sharp_frames.append(f)
                sharp_ids.append(fid)
                sharp_blurs.append(bscore)

        if len(sharp_frames) < 4:
            sharp_frames = raw_frames
            sharp_ids = raw_ids
            sharp_blurs = raw_blurs

        # Prepare low-res thumbnails for optical flow computation
        downscale_w, downscale_h = 240, 160
        thumbnails = [
            cv2.resize(
                cv2.cvtColor(f, cv2.COLOR_RGB2GRAY),
                (downscale_w, downscale_h),
                interpolation=cv2.INTER_AREA,
            )
            for f in sharp_frames
        ]

        # Keyframe selection: maintain sufficient parallax (baseline) and 60-80% overlap
        selected_indices = [0]
        last_idx = 0

        target_count = min(self.max_frames, len(sharp_frames))
        min_stride = max(1, len(sharp_frames) // (target_count * 3))

        for i in range(1, len(sharp_frames)):
            stride = i - last_idx
            if stride < min_stride:
                continue

            mag, overlap = self._estimate_flow_and_overlap(
                thumbnails[last_idx], thumbnails[i]
            )

            # Accept frame if there is enough parallax motion (> 2.5px downscaled)
            # and overlap is between 40% and 85% (avoiding identical frames or disconnected jumps)
            motion_sufficient = mag >= 2.5
            overlap_good = 0.40 <= overlap <= 0.92
            too_far = stride >= min_stride * 5

            if (motion_sufficient and overlap_good) or too_far:
                selected_indices.append(i)
                last_idx = i
                if len(selected_indices) >= self.max_frames:
                    break

        if len(selected_indices) < 2:
            selected_indices = list(range(min(4, len(sharp_frames))))

        selected_frames = [sharp_frames[i] for i in selected_indices]
        selected_ids = [sharp_ids[i] for i in selected_indices]
        self.blur_scores = [sharp_blurs[i] for i in selected_indices]

        # Compute overlap scores and feature counts between consecutive selected keyframes
        self.overlap_scores = [1.0]
        self.feature_counts = []
        detector = cv2.SIFT_create(1500)

        self.keyframe_metadata = []
        for k, (f, fid, bscore) in enumerate(zip(selected_frames, selected_ids, self.blur_scores)):
            gray = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
            kp = detector.detect(gray, None)
            f_count = len(kp) if kp else 0
            self.feature_counts.append(f_count)

            ov = 1.0
            if k > 0:
                _, ov = self._estimate_flow_and_overlap(
                    thumbnails[selected_indices[k - 1]],
                    thumbnails[selected_indices[k]],
                )
                self.overlap_scores.append(ov)

            self.keyframe_metadata.append({
                "frame_id": int(fid),
                "keyframe_index": int(k),
                "timestamp_sec": round(float(fid) / max(fps, 1.0), 3),
                "sharpness_laplacian": round(float(bscore), 2),
                "feature_count": int(f_count),
                "overlap_prev": round(float(ov), 3),
                "selected": True,
            })

        # Calculate camera intrinsics K from standard field of view
        h, w = selected_frames[0].shape[:2]
        cx = w / 2.0
        cy = h / 2.0
        # Horizontal FOV parameterization: fx = (w / 2) / tan(fov_rad / 2)
        fov_rad = np.radians(self.fov_degrees)
        fx = (w / 2.0) / np.tan(fov_rad / 2.0)
        fy = fx  # square pixels
        K = np.array([
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

        return selected_frames, selected_ids, K, fps

    def save_debug_keyframes(self, frames: list[np.ndarray], output_dir: Path):
        """Saves selected keyframes and metadata to 01_keyframes/ debug directory."""
        stage_dir = output_dir / "01_keyframes"
        stage_dir.mkdir(parents=True, exist_ok=True)
        import json
        for idx, frame in enumerate(frames):
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(stage_dir / f"frame_{idx:04d}.jpg"), bgr)

        meta_path = stage_dir / "keyframes_metadata.json"
        meta_path.write_text(json.dumps(self.keyframe_metadata, indent=2), encoding="utf-8")
        return stage_dir

