from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import cv2
import numpy as np
import trimesh
from PIL import Image
from sage.material_hints import estimate_transparency


def _safe_crop(
    img: np.ndarray,
    ymin: int,
    ymax: int,
    xmin: int,
    xmax: int,
    fallback_bgr: Tuple[int, int, int] = (220, 220, 220),
    min_dim: int = 4,
) -> np.ndarray:
    """Safely crops a subregion from an image with boundary clamping and robust fallback."""
    if img is None or img.size == 0:
        return np.full((128, 128, 3), fallback_bgr, dtype=np.uint8)

    h, w = img.shape[:2]
    y1 = max(0, min(int(ymin), h - 1))
    y2 = max(0, min(int(ymax), h))
    x1 = max(0, min(int(xmin), w - 1))
    x2 = max(0, min(int(xmax), w))

    if (y2 - y1) >= min_dim and (x2 - x1) >= min_dim:
        patch = img[y1:y2, x1:x2]
        if patch.size > 0 and patch.shape[0] > 0 and patch.shape[1] > 0:
            return patch.copy()

    # Relative center fallback based on image shape
    cy1, cy2 = int(h * 0.25), int(h * 0.75)
    cx1, cx2 = int(w * 0.25), int(w * 0.75)
    if cy2 > cy1 and cx2 > cx1:
        patch = img[cy1:cy2, cx1:cx2]
        if patch.size > 0 and patch.shape[0] > 0 and patch.shape[1] > 0:
            return patch.copy()

    # Synthetic solid color patch
    return np.full((128, 128, 3), fallback_bgr, dtype=np.uint8)


def _to_rgb_image(patch_bgr: np.ndarray, fallback_rgb: Tuple[int, int, int] = (220, 220, 220)) -> Image.Image:
    """Converts a BGR numpy array to a PIL RGB Image safely without throwing OpenCV assertion errors."""
    if patch_bgr is None or patch_bgr.size == 0 or patch_bgr.shape[0] == 0 or patch_bgr.shape[1] == 0:
        patch_bgr = np.full((128, 128, 3), fallback_rgb[::-1], dtype=np.uint8)
    try:
        rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB)
    except Exception:
        rgb = np.full((128, 128, 3), fallback_rgb, dtype=np.uint8)
    return Image.fromarray(rgb)


class SceneTexturingEngine:
    """Dynamic Texturing & Material Engine for SAGE-4D.
    Extracts surface textures and configures physically plausible PBR materials
    dynamically for whatever objects exist in the scene.
    """

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.textures_dir = output_dir / "textures"
        self.textures_dir.mkdir(parents=True, exist_ok=True)

    def extract_and_apply_textures(
        self,
        objects: Dict[str, trimesh.Trimesh],
        keyframe_bgr: np.ndarray,
        masks: Dict[str, np.ndarray],
    ) -> Dict[str, trimesh.Trimesh]:
        """Extracts source textures and assigns PBR materials dynamically to all reconstructed meshes."""
        h, w = keyframe_bgr.shape[:2]

        for obj_name, mesh in objects.items():
            if mesh is None or len(mesh.vertices) == 0:
                continue

            clean_name = obj_name.lower().replace(" ", "_")
            m = masks.get(obj_name)
            if m is None:
                m = masks.get(f"CLASS_{obj_name.upper()}")

            if m is not None and np.sum(m > 0) > 30:
                pts = np.where(m > 0)
                ymin, ymax = int(pts[0].min()), int(pts[0].max())
                xmin, xmax = int(pts[1].min()), int(pts[1].max())
                patch = _safe_crop(keyframe_bgr, ymin, ymax, xmin, xmax)
            else:
                # Proportional central sample
                patch = _safe_crop(keyframe_bgr, int(h * 0.3), int(h * 0.7), int(w * 0.3), int(w * 0.7))

            tex_img = _to_rgb_image(patch)
            tex_path = self.textures_dir / f"{clean_name}_diffuse.png"
            tex_img.save(str(tex_path), format="PNG")

            # Material setup:
            n_v = len(mesh.vertices)

            # Observation-driven transparency estimation using patch statistics & weak semantic prior
            transp_info = estimate_transparency(semantic_name=obj_name, image_patch=patch)

            # Case A: High-confidence transparent / refractive material
            if transp_info.get("is_transparent", False):
                tint = np.array([235, 245, 255, 75], dtype=np.uint8)
                mesh.visual = trimesh.visual.ColorVisuals(vertex_colors=np.tile(tint, (n_v, 1)))
            # Case B: Standard surface
            else:
                # If mesh already has true colors transferred from 3D point cloud, preserve them!
                has_vertex_colors = (
                    hasattr(mesh.visual, "vertex_colors")
                    and mesh.visual.vertex_colors is not None
                    and len(mesh.visual.vertex_colors) == n_v
                )
                if not has_vertex_colors:
                    # Assign representative diffuse color from texture patch
                    avg_color = np.array(tex_img.resize((1, 1))).flatten()
                    rgba = np.array([avg_color[0], avg_color[1], avg_color[2], 255], dtype=np.uint8)
                    mesh.visual = trimesh.visual.ColorVisuals(vertex_colors=np.tile(rgba, (n_v, 1)))

        return objects
