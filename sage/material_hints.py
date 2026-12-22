"""SAGE-4D Material and Geometry Hints Module.

Observation-driven analysis providing weak priors and soft hints.
Never dictates binary decisions or hardcoded geometry mappings.
The uploaded video and its observed geometry are the primary sources of truth.
"""

from typing import Dict, Any, Optional
import numpy as np
import cv2


def estimate_transparency(
    semantic_name: str = "",
    depth_confidence: float = 0.5,
    edge_sharpness: float = 0.5,
    color_variance: float = 50.0,
    image_patch: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Estimates transparency confidence based primarily on observational data,
    using semantic class name as a weak prior (maximum ~30% influence).

    Returns:
        {
            "transparency_confidence": float (0.0 = completely opaque, 1.0 = highly transparent),
            "is_transparent": bool (True if confidence > 0.60),
            "signals": dict of individual signal contributions
        }
    """
    # 1. Semantic weak prior (~30% weight)
    lower_name = semantic_name.lower().strip() if semantic_name else ""
    semantic_signal = 0.1
    if any(k in lower_name for k in ("glass", "crystal", "transparent", "lens", "window")):
        semantic_signal = 0.85
    elif any(k in lower_name for k in ("bottle", "cup", "vase", "fluid", "liquid", "beverage", "water")):
        semantic_signal = 0.65
    elif any(k in lower_name for k in ("metal", "wood", "stone", "concrete", "cloth", "paper", "plastic")):
        semantic_signal = 0.15

    # 2. Image observation signals (if patch is available)
    if image_patch is not None and image_patch.size > 0:
        if len(image_patch.shape) == 3 and image_patch.shape[2] >= 3:
            gray = cv2.cvtColor(image_patch, cv2.COLOR_RGB2GRAY if image_patch.shape[2] == 3 else cv2.COLOR_BGR2GRAY)
            std_dev = float(np.std(gray))
            laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            color_variance = std_dev
            edge_sharpness = min(1.0, laplacian_var / 500.0)

    # Glass typically exhibits background pass-through resulting in high interior color variance
    # or specular highlight spikes with lower local depth confidence.
    variance_signal = float(np.clip(color_variance / 80.0, 0.0, 1.0))
    depth_signal = float(np.clip(1.0 - depth_confidence, 0.0, 1.0))

    # 3. Weighted combination (Observational evidence dominates at ~70%)
    # - Semantic prior: 30%
    # - Depth uncertainty (refraction/transparency artifacts): 40%
    # - Visual texture variance: 30%
    transparency_confidence = float(np.clip(
        0.30 * semantic_signal + 0.40 * depth_signal + 0.30 * variance_signal,
        0.0,
        1.0,
    ))

    return {
        "transparency_confidence": round(transparency_confidence, 3),
        "is_transparent": transparency_confidence > 0.60,
        "signals": {
            "semantic_prior": round(semantic_signal, 3),
            "depth_uncertainty_signal": round(depth_signal, 3),
            "visual_variance_signal": round(variance_signal, 3),
        },
    }


def infer_material_hint(semantic_name: str) -> Dict[str, Any]:
    """Provides conservative material hints based on semantic labels with confidence.
    Never forces fixed geometry or overrides physical reconstruction.
    
    Returns:
        {
            "material_hint": str,
            "confidence": float,
            "roughness_hint": float,
            "metallic_hint": float,
            "transmission_hint": float
        }
    """
    lower_name = semantic_name.lower().strip() if semantic_name else ""

    if not lower_name or lower_name == "environment":
        return {
            "material_hint": "environment_diffuse",
            "confidence": 0.85,
            "roughness_hint": 0.8,
            "metallic_hint": 0.0,
            "transmission_hint": 0.0,
        }

    # Common semantic hints with soft defaults
    if any(k in lower_name for k in ("glass", "crystal", "window")):
        return {
            "material_hint": "transparent_pbr",
            "confidence": 0.80,
            "roughness_hint": 0.1,
            "metallic_hint": 0.0,
            "transmission_hint": 0.85,
        }
    elif any(k in lower_name for k in ("cup", "bottle", "vase", "jar")):
        return {
            "material_hint": "container_pbr",
            "confidence": 0.65,
            "roughness_hint": 0.3,
            "metallic_hint": 0.05,
            "transmission_hint": 0.3,
        }
    elif any(k in lower_name for k in ("car", "truck", "bus", "train", "motorcycle", "vehicle")):
        return {
            "material_hint": "automotive_pbr",
            "confidence": 0.75,
            "roughness_hint": 0.3,
            "metallic_hint": 0.6,
            "transmission_hint": 0.0,
        }
    elif any(k in lower_name for k in ("table", "chair", "sofa", "bed", "desk", "bench", "furniture")):
        return {
            "material_hint": "furniture_pbr",
            "confidence": 0.70,
            "roughness_hint": 0.7,
            "metallic_hint": 0.05,
            "transmission_hint": 0.0,
        }
    elif any(k in lower_name for k in ("tree", "plant", "flower", "leaf", "bush", "vegetation")):
        return {
            "material_hint": "organic_pbr",
            "confidence": 0.75,
            "roughness_hint": 0.6,
            "metallic_hint": 0.0,
            "transmission_hint": 0.0,
        }
    elif any(k in lower_name for k in ("building", "wall", "roof", "facade", "column", "slab", "concrete")):
        return {
            "material_hint": "concrete_pbr",
            "confidence": 0.85,
            "roughness_hint": 0.85,
            "metallic_hint": 0.05,
            "transmission_hint": 0.0,
        }
    elif any(k in lower_name for k in ("rubble", "ground", "debris", "stone", "terrain")):
        return {
            "material_hint": "rubble_pbr",
            "confidence": 0.80,
            "roughness_hint": 0.90,
            "metallic_hint": 0.0,
            "transmission_hint": 0.0,
        }
    elif any(k in lower_name for k in ("phone", "laptop", "keyboard", "monitor", "screen", "tv")):
        return {
            "material_hint": "electronics_pbr",
            "confidence": 0.70,
            "roughness_hint": 0.3,
            "metallic_hint": 0.4,
            "transmission_hint": 0.0,
        }

    # Default general surface
    return {
        "material_hint": "standard_pbr",
        "confidence": 0.50,
        "roughness_hint": 0.5,
        "metallic_hint": 0.0,
        "transmission_hint": 0.0,
    }


def infer_geometry_hint(points: np.ndarray, normals: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """OBSERVATION-ONLY geometric classification derived strictly from point cloud PCA.
    
    IMPORTANT: This function intentionally accepts NO semantic_name parameter.
    Geometry is classified solely on physical 3D spatial distribution.
    
    Returns:
        {
            "geometry_hint": "volumetric" | "planar" | "elongated" | "general",
            "planarity": float,
            "linearity": float,
            "sphericity": float,
            "confidence": float,
            "eigenvalues": list[float]
        }
    """
    if points is None or len(points) < 4:
        return {
            "geometry_hint": "general",
            "planarity": 0.0,
            "linearity": 0.0,
            "sphericity": 0.0,
            "confidence": 0.0,
            "eigenvalues": [0.0, 0.0, 0.0],
        }

    # Center points and compute covariance matrix
    pts = points.astype(np.float64)
    centroid = np.mean(pts, axis=0)
    centered = pts - centroid

    cov = np.cov(centered, rowvar=False)
    if cov.shape != (3, 3) or not np.all(np.isfinite(cov)):
        return {
            "geometry_hint": "general",
            "planarity": 0.0,
            "linearity": 0.0,
            "sphericity": 0.0,
            "confidence": 0.0,
            "eigenvalues": [0.0, 0.0, 0.0],
        }

    # Compute eigenvalues sorted descending: l1 >= l2 >= l3 >= 0
    eigvals, _ = np.linalg.eigh(cov)
    eigvals = np.sort(np.maximum(eigvals, 0.0))[::-1]
    l1, l2, l3 = eigvals[0], eigvals[1], eigvals[2]
    total_var = float(l1 + l2 + l3)

    if total_var < 1e-8:
        return {
            "geometry_hint": "general",
            "planarity": 0.0,
            "linearity": 0.0,
            "sphericity": 0.0,
            "confidence": 0.0,
            "eigenvalues": [0.0, 0.0, 0.0],
        }

    # Standard geometric dimensionality features:
    # Linearity = (l1 - l2) / l1
    # Planarity = (l2 - l3) / l1
    # Sphericity / Omnivariance = l3 / l1
    l1_safe = max(l1, 1e-8)
    linearity = float((l1 - l2) / l1_safe)
    planarity = float((l2 - l3) / l1_safe)
    sphericity = float(l3 / l1_safe)

    # Classify based on dominant eigenvalue distribution
    if planarity > 0.60 and sphericity < 0.15:
        geometry_hint = "planar"
        confidence = float(planarity)
    elif linearity > 0.60 and planarity < 0.25:
        geometry_hint = "elongated"
        confidence = float(linearity)
    elif sphericity > 0.20:
        geometry_hint = "volumetric"
        confidence = float(min(1.0, sphericity * 3.0))
    else:
        geometry_hint = "general"
        confidence = 0.50

    return {
        "geometry_hint": geometry_hint,
        "planarity": round(planarity, 4),
        "linearity": round(linearity, 4),
        "sphericity": round(sphericity, 4),
        "confidence": round(confidence, 3),
        "eigenvalues": [round(float(v), 6) for v in eigvals],
    }
