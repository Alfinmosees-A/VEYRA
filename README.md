# VEYRA: Reality, Reconstructed.
### AI Spatial Reconstruction Engine

VEYRA is a professional, full-stack AI and Computer Vision spatial reconstruction engine that converts monocular video into geometrically consistent, navigable 3D environments and isolated 3D object assets with real-time pipeline telemetry, interactive WebGL 3D visualization, and automated quality evaluation.

---

## Quick Launch on Windows

Launch the complete application with a single click:

```cmd
START_VEYRA.bat
```

*(Or use `START_SAGE4D.bat` which automatically forwards to `START_VEYRA.bat`)*.

Or start components individually:
- **Backend**: `START_BACKEND.bat` (FastAPI + Uvicorn server on `http://localhost:8000`)
- **Frontend**: `START_FRONTEND.bat` (Opens the VEYRA web application in your default browser)

---

## Web Application Features

### 1. Video Ingestion & Configuration (Left Panel)
- **Drag & Drop** or file browse for `.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`.
- **Automatic Client Metadata Extraction**: Immediate inspection of resolution, framerate, video duration, file size, and keyframe thumbnail.
- **Dual Reconstruction Modes**:
  - **Environment Mode (Default)**: Reconstructs the total 3D scene across all visual surfaces.
  - **Target Object Mode**: Isolates specific objects (e.g. `car`, `chair`, `bottle`, `person`, `tree`) using YOLOv11 semantic segmentation.
- **Progressive Parameter Disclosure**:
  - *Basic*: Maximum Frames (15–150), Frame Resolution (640–1920px).
  - *Advanced*: Spatial Voxel Size (0.005–0.1m), Poisson Depth (7–11), Segmentation Confidence (0.15–0.85), Depth Bounds (0.1–150.0m).

### 2. Live Reconstruction Pipeline (Center Panel)
- **8 Discrete Engineering Stages**:
  1. `01 Video Ingestion`: Frame decoding, scaling, and camera intrinsics matrix estimation ($K$).
  2. `02 Object Segmentation`: YOLOv11 instance segmentation and mask extraction.
  3. `03 Depth Estimation`: Dense metric/relative depth mapping via Depth-Anything-V2.
  4. `04 Camera Pose Tracking`: Feature correspondence matching and RGB-D PnP visual odometry.
  5. `05 3D Point Cloud Fusion`: Backprojection to camera space, coordinate transformation, outlier filtering, and voxel downsampling.
  6. `06 Mesh Reconstruction`: Screened Poisson surface reconstruction, boundary cleaning, decimation, and vertex color transfer.
  7. `07 Quality Analysis`: Clarity score evaluation, coverage calculation, and 6-angle turntable rendering.
  8. `08 Model Export & Previews`: GLB, OBJ, PLY deliverable generation and WebGL viewer bundling.
- **Live WebSocket Progress**: Sub-progress tracking per frame with real-time operational messages and elapsed timing.
- **VEYRA Reconstruction Diagnostics**: Real-time telemetry displaying frames processed, segmented frames, confidence, feature matches, point count, mesh vertices, and triangles.

### 3. Interactive 3D WebGL Viewer (Center Stage)
- **Three.js WebGL Engine**: Automatically loads and renders the actual generated `model.glb`.
- **Camera Controls**:
  - Orbit camera (Left-drag to rotate, Right-drag to pan, Scroll to zoom).
  - **Fit Model**: Automatically frames and centers the model based on its bounding box.
  - **Top-Down Plan View**: Inspect room layout or object footprint from directly above.
  - **WASD Walkthrough Mode**: Fly through the interior of 3D reconstructed environments using <kbd>W</kbd> <kbd>A</kbd> <kbd>S</kbd> <kbd>D</kbd> keys, <kbd>Space</kbd> (ascend), and <kbd>Shift</kbd> (descend).
- **Inspection Tools**:
  - Wireframe mode toggle.
  - Auto-rotate toggle for presentation demos.
  - Dynamic lighting boost (ambient + directional light control).
  - Floor grid and axis coordinate helpers.

### 4. Model Inspector & Quality Report
- **Model Geometry**: Real-time vertex count, triangle count, and physical bounding box dimensions ($X \times Y \times Z$ in meters).
- **VEYRA Clarity Score**: Composite score (0–100) evaluating viewpoint coverage, surface topology, point density, and feature match stability.
- **Automated Issue Detection**: Reports specific issues detected by the backend (e.g., low viewpoint coverage, sparse geometry, low feature correspondences).
- **Turntable Gallery**: 6 multi-angle preview snapshots ($0^\circ, 60^\circ, 120^\circ, 180^\circ, 240^\circ, 300^\circ$) and a composite multi-view grid.

### 5. Export Deliverables
One-click downloads directly from the UI:
- `Download GLB`: Packed binary 3D model with vertex colors (compatible with Web, Blender, Unity, Unreal).
- `Download OBJ`: Wavefront OBJ mesh with normals and colors.
- `Download PLY`: Colored dense 3D point cloud.

---

## Architecture & Codebase Structure

```
sage4d_poc/
├── backend/                        # FastAPI Backend & Adapter
│   ├── main.py                     # VEYRA entry point, CORS, static file mounting
│   ├── api/
│   │   ├── routes.py               # REST API endpoints & WebSocket handler
│   │   └── websocket.py            # Live progress broadcast manager
│   ├── services/
│   │   ├── pipeline_adapter.py     # WebPipelineAdapter wrapping reconstruction modules
│   │   └── job_manager.py          # Background execution, file validation, metadata
│   └── models/
│       └── schemas.py              # Pydantic schemas for requests, metrics, and errors
│
├── frontend/                       # VEYRA Web UI (Vanilla HTML/CSS/JS + Three.js)
│   ├── index.html                  # Single-page application shell
│   ├── model.html                  # Dedicated 3D presentation viewer
│   ├── assets/                     # VEYRA spatial vector brand assets (SVG)
│   │   ├── veyra-logo.svg          # Full typographic & spatial brand mark
│   │   ├── veyra-icon.svg          # Spatial 3D vertex icon
│   │   └── favicon.svg             # Application favicon
│   ├── css/
│   │   └── main.css                # Dark technical engineering design system
│   └── js/
│       ├── app.js                  # Master application orchestrator
│       ├── api.js                  # REST API client
│       ├── websocket.js            # Real-time WebSocket streaming client
│       ├── viewer3d.js             # Three.js 3D viewport with Orbit & Walk mode
│       ├── dedicated_viewer.js     # Standalone full 3D viewer orchestrator
│       ├── pipeline.js             # 8-stage progress visualizer & telemetry
│       ├── upload.js               # Drag-and-drop video ingestion
│       └── quality.js              # Quality report & turntable gallery
│
├── sage/                           # Core Reconstruction Engine
│   ├── video.py                    # VideoReader
│   ├── segmentation.py             # ObjectSegmenter (YOLO)
│   ├── depth.py                    # DepthEstimator (Depth-Anything-V2)
│   ├── pose.py                     # PoseEstimator (RGB-D PnP)
│   ├── fusion.py                   # PointCloudBuilder (Adaptive Bounds)
│   ├── mesh.py                     # MeshReconstructor (Poisson)
│   ├── clarity.py                  # ClarityEngine
│   ├── render.py                   # PreviewRenderer (Turntable)
│   └── viewer.py                   # Standalone WebGL Viewer generator
│
├── jobs/                           # Isolated job workspaces (per-job storage)
├── output/                         # Legacy CLI output directory
├── START_VEYRA.bat                 # Primary Windows application launcher
├── START_SAGE4D.bat                # Backward-compatibility launcher
├── START_BACKEND.bat               # Backend server launcher
├── START_FRONTEND.bat              # Browser frontend launcher
└── requirements.txt                # Python dependencies
```

---

## REST & WebSocket API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/system/status` | System health, GPU availability, CUDA status, model readiness |
| `POST` | `/api/upload` | Upload video file (multipart form data) |
| `POST` | `/api/reconstruct` | Start background reconstruction pipeline |
| `POST` | `/api/jobs/{job_id}/cancel` | Cancel in-progress reconstruction |
| `GET` | `/api/jobs/{job_id}` | Full job status, configuration, and artifact links |
| `GET` | `/api/jobs/{job_id}/status` | Lightweight status and current stage |
| `GET` | `/api/jobs/{job_id}/report` | Structured quality report (`report.json`) |
| `GET` | `/api/jobs/{job_id}/model/{filename}` | Stream or download `model.glb`, `model.obj`, `pointcloud.ply` |
| `GET` | `/api/jobs/{job_id}/previews` | List generated turntable preview filenames |
| `GET` | `/api/jobs/{job_id}/preview/{filename}` | Serve turntable PNG preview images |
| `GET` | `/api/jobs/{job_id}/thumbnail` | Serve first-frame video thumbnail |
| `DELETE` | `/api/jobs/{job_id}` | Delete job and clean up files |
| `WS` | `/api/ws/{job_id}` | Real-time WebSocket connection for progress streaming |

---

## Hardware & Environment Support

- **Target OS**: Windows 10 / 11.
- **Python**: 3.12 (in `.venv`).
- **GPU Acceleration**:
  - Automatically detects NVIDIA CUDA devices (e.g. RTX 4060).
  - When CUDA is available in PyTorch, inference operates on GPU (`cuda`).
  - Seamlessly falls back to CPU execution when PyTorch is installed without CUDA wheels.
- **Memory Management**:
  - Single-worker queue prevents concurrent GPU memory exhaustion.
  - Spatial voxel filtering prevents excessive point counts.
  - Quadric decimation ensures exported GLB meshes remain lightweight for fluid browser rendering.

---

## Research Roadmap

- **Current Working Architecture**:
  Monocular Video → Frame Sampling → YOLOv11 Semantic Segmentation → Depth-Anything-V2 Metric Scaling → RGB-D PnP Odometry → 3D Voxel Fusion → Screened Poisson Surface Reconstruction → Multi-angle Preview Renders → Interactive WebGL Environment.

- **Research Roadmap Upgrades**:
  - **Multi-View SLAM / COLMAP**: Dense feature matching, full bundle adjustment, and loop closure.
  - **Cross-Modal Semantic Grounding**: Zero-shot open-vocabulary 3D segmentation via language-vision alignment.
  - **Semantic-Geometric World Model**: Dynamic hierarchical scene graphs decomposing environments into objects, surfaces, and affordances.
  - **4D Temporal Modeling**: Separation of static background structures from dynamic moving actors over time.
  - **Closed-Loop Self-Correction**: Uncertainty estimation with targeted densification in occluded regions.
