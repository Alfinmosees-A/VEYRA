"""Job lifecycle and background execution manager for VEYRA."""
import os
import time
import json
import uuid
import hashlib
import asyncio
from pathlib import Path
from typing import Dict, Optional, Any, Callable
from concurrent.futures import ThreadPoolExecutor

import cv2
from sage.config import Config
from backend.models.schemas import (
    JobStatusResponse,
    ProgressEvent,
    JobErrorDetails,
    ReconstructionConfigRequest,
)
from backend.services.pipeline_adapter import (
    WebPipelineAdapter,
    PipelineCancelledException,
    PipelineExecutionError,
)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
JOBS_DIR = BASE_DIR / "jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
MAX_FILE_SIZE = 500 * 1024 * 1024  # 500 MB


class JobRecord:
    def __init__(self, job_id: str, video_path: Path, video_filename: str):
        self.job_id = job_id
        self.video_path = video_path
        self.video_filename = video_filename
        self.status = "queued"  # queued, running, completed, failed, cancelled
        self.stage_id: Optional[str] = None
        self.stage_name: Optional[str] = None
        self.stage_number: Optional[int] = None
        self.total_stages: int = 8
        self.progress: float = 0.0
        self.message: Optional[str] = "Job queued. Ready for VEYRA reconstruction."
        self.metrics: Dict[str, Any] = {}
        self.error: Optional[JobErrorDetails] = None
        self.created_at: float = time.time()
        self.updated_at: float = time.time()
        self.cancelled: bool = False
        self.video_metadata: Dict[str, Any] = {}
        self.artifacts: Dict[str, str] = {}

    def to_response(self) -> JobStatusResponse:
        return JobStatusResponse(
            job_id=self.job_id,
            status=self.status,
            stage_id=self.stage_id,
            stage_name=self.stage_name,
            stage_number=self.stage_number,
            total_stages=self.total_stages,
            progress=self.progress,
            message=self.message,
            metrics=self.metrics,
            error=self.error,
            created_at=self.created_at,
            updated_at=self.updated_at,
            video_filename=self.video_filename,
            video_metadata=self.video_metadata,
            artifacts=self.artifacts,
        )


class JobManager:
    def __init__(self):
        self._jobs: Dict[str, JobRecord] = {}
        self._executor = ThreadPoolExecutor(max_workers=1)  # 1 heavy 3D reconstruction at a time
        self._ws_broadcaster: Optional[Callable[[str, Dict[str, Any]], Any]] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._load_existing_jobs()

    def set_loop(self, loop: asyncio.AbstractEventLoop):
        self._loop = loop

    def set_ws_broadcaster(self, broadcaster: Callable[[str, Dict[str, Any]], Any]):
        self._ws_broadcaster = broadcaster

    def _load_existing_jobs(self):
        """Discovers existing jobs in the jobs directory."""
        if not JOBS_DIR.exists():
            return
        for job_folder in JOBS_DIR.iterdir():
            if job_folder.is_dir():
                meta_file = job_folder / "job_meta.json"
                if meta_file.exists():
                    try:
                        data = json.loads(meta_file.read_text(encoding="utf-8"))
                        orig_filename = data.get("video_filename", "input.mp4")
                        saved_vpath = data.get("video_path")
                        if saved_vpath and (job_folder / saved_vpath).exists():
                            video_path = job_folder / saved_vpath
                        elif (job_folder / "input.mp4").exists():
                            video_path = job_folder / "input.mp4"
                        else:
                            candidates = [f for f in job_folder.iterdir() if f.stem == "input" and f.suffix.lower() in ALLOWED_EXTENSIONS]
                            if candidates:
                                video_path = candidates[0]
                            elif (job_folder / orig_filename).exists():
                                video_path = job_folder / orig_filename
                            else:
                                video_path = job_folder / "input.mp4"

                        record = JobRecord(
                            job_id=data["job_id"],
                            video_path=video_path,
                            video_filename=orig_filename,
                        )
                        status = data.get("status", "completed")
                        has_model = (job_folder / "model.glb").exists() or (job_folder / "scene.glb").exists()
                        if status in ("running", "queued"):
                            status = "completed" if has_model else "cancelled"
                            data["status"] = status
                            data["message"] = "Completed" if has_model else "Interrupted by server restart."
                        record.status = status
                        record.progress = data.get("progress", 1.0)
                        record.message = data.get("message", "Completed")
                        record.metrics = data.get("metrics", {})
                        record.video_metadata = data.get("video_metadata", {})
                        record.artifacts = data.get("artifacts", {})
                        record.created_at = data.get("created_at", time.time())
                        record.updated_at = data.get("updated_at", time.time())
                        self._jobs[record.job_id] = record
                        self._save_job_meta(record)
                    except Exception:
                        pass

    def _save_job_meta(self, record: JobRecord):
        job_folder = JOBS_DIR / record.job_id
        if job_folder.exists():
            meta_file = job_folder / "job_meta.json"
            try:
                data = {
                    "job_id": record.job_id,
                    "status": record.status,
                    "progress": record.progress,
                    "message": record.message,
                    "stage_id": record.stage_id,
                    "stage_name": record.stage_name,
                    "metrics": record.metrics,
                    "video_filename": record.video_filename,
                    "video_path": record.video_path.name if record.video_path else "input.mp4",
                    "video_metadata": record.video_metadata,
                    "artifacts": record.artifacts,
                    "created_at": record.created_at,
                    "updated_at": record.updated_at,
                }
                if record.error:
                    data["error"] = record.error.model_dump()
                meta_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
            except Exception:
                pass

    def create_job(self, filename: str, content: bytes) -> JobRecord:
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise ValueError(f"Unsupported file format '{ext}'. Allowed formats: {', '.join(ALLOWED_EXTENSIONS)}")

        if len(content) > MAX_FILE_SIZE:
            raise ValueError(f"File size exceeds {MAX_FILE_SIZE // (1024 * 1024)} MB limit.")

        sha256_hash = hashlib.sha256(content).hexdigest()
        job_id = uuid.uuid4().hex[:12]
        job_folder = JOBS_DIR / job_id
        job_folder.mkdir(parents=True, exist_ok=True)

        # Sanitize filename
        safe_name = f"input{ext}"
        dest_path = job_folder / safe_name
        dest_path.write_bytes(content)

        print(f"\n[UPLOAD] Received video: {filename} ({len(content):,} bytes)")
        print(f"[JOB] Created job: {job_id}")
        print(f"[INPUT] Processing: {dest_path}")
        print(f"[INPUT] SHA-256: {sha256_hash}")

        record = JobRecord(job_id=job_id, video_path=dest_path, video_filename=filename)
        
        # Extract video metadata
        video_meta = self._extract_video_metadata(dest_path, len(content), filename)
        video_meta["sha256"] = sha256_hash
        record.video_metadata = video_meta

        # Write isolated input_metadata.json
        input_meta = {
            "job_id": job_id,
            "filename": filename,
            "sha256": sha256_hash,
            "size_bytes": len(content),
            "size_formatted": video_meta.get("size_formatted", f"{len(content)/(1024*1024):.1f} MB"),
            "duration_sec": video_meta.get("duration_sec", 0),
            "width": video_meta.get("width", 0),
            "height": video_meta.get("height", 0),
            "resolution": video_meta.get("resolution", "unknown"),
            "fps": video_meta.get("fps", 0),
            "frame_count": video_meta.get("frame_count", 0),
            "created_at": time.time(),
        }
        (job_folder / "input_metadata.json").write_text(json.dumps(input_meta, indent=2), encoding="utf-8")
        
        self._jobs[job_id] = record
        self._save_job_meta(record)
        return record

    def _extract_video_metadata(self, video_path: Path, file_size: int, orig_name: str) -> Dict[str, Any]:
        meta = {
            "name": orig_name,
            "size_bytes": file_size,
            "size_formatted": f"{file_size / (1024 * 1024):.1f} MB",
            "duration_sec": 0,
            "width": 0,
            "height": 0,
            "fps": 0,
            "frame_count": 0,
            "has_thumbnail": False,
        }
        try:
            cap = cv2.VideoCapture(str(video_path))
            if cap.isOpened():
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                duration = frame_count / fps if fps > 0 else 0

                meta["frame_count"] = frame_count
                meta["fps"] = round(fps, 2)
                meta["width"] = width
                meta["height"] = height
                meta["resolution"] = f"{width}x{height}"
                meta["duration_sec"] = round(duration, 1)

                # Generate a thumbnail from the first good frame
                ok, bgr = cap.read()
                if ok:
                    thumb_path = video_path.parent / "thumbnail.jpg"
                    # Resize thumbnail to max 480w
                    th_h, th_w = bgr.shape[:2]
                    scale = min(1.0, 480 / max(th_w, th_h))
                    thumb_img = cv2.resize(bgr, (int(th_w * scale), int(th_h * scale)))
                    cv2.imwrite(str(thumb_path), thumb_img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    meta["has_thumbnail"] = True

                    # Automatic YOLO object pre-scan on keyframe
                    try:
                        base_dir = Path(__file__).resolve().parent.parent.parent
                        yolo_weights = base_dir / "yolo11x-seg.pt"
                        if yolo_weights.exists():
                            from ultralytics import YOLO
                            yolo = YOLO(str(yolo_weights))
                            preds = yolo(bgr, verbose=False)[0]
                            detected = [yolo.names[int(c)] for c in preds.boxes.cls]
                            meta["detected_objects"] = list(dict.fromkeys(detected))[:5]
                    except Exception as e:
                        meta["detected_objects"] = []

                cap.release()
        except Exception:
            pass
        return meta

    def get_job(self, job_id: str) -> Optional[JobRecord]:
        return self._jobs.get(job_id)

    def cancel_job(self, job_id: str) -> bool:
        record = self._jobs.get(job_id)
        if not record:
            return False
        if record.status in ("running", "queued"):
            record.cancelled = True
            record.status = "cancelled"
            record.message = "Reconstruction was cancelled by user."
            record.updated_at = time.time()
            self._save_job_meta(record)
            self._broadcast_event(job_id, {
                "event": "cancelled",
                "job_id": job_id,
                "message": "Reconstruction cancelled.",
            })
            return True
        return False

    def delete_job(self, job_id: str) -> bool:
        record = self._jobs.get(job_id)
        if not record:
            return False
        self.cancel_job(job_id)
        self._jobs.pop(job_id, None)
        
        # Clean filesystem
        job_folder = JOBS_DIR / job_id
        if job_folder.exists():
            try:
                import shutil
                shutil.rmtree(job_folder, ignore_errors=True)
            except Exception:
                pass
        return True

    def start_reconstruction(self, req: ReconstructionConfigRequest) -> JobRecord:
        record = self._jobs.get(req.job_id)
        if not record:
            raise ValueError(f"Job {req.job_id} not found.")

        if record.status == "running":
            raise ValueError(f"Job {req.job_id} is already running.")

        record.status = "queued"
        record.progress = 0.0
        record.message = "Queued for VEYRA reconstruction..."
        record.error = None
        record.cancelled = False
        record.updated_at = time.time()
        self._save_job_meta(record)

        # Broadcast queued status right away so client UI knows it was accepted
        self._broadcast_event(record.job_id, {
            "event": "status_change",
            "job_id": record.job_id,
            "status": "queued",
            "message": record.message,
            "progress": 0.0,
        })

        # Submit to background executor
        self._executor.submit(self._run_job_sync, req, record)
        return record

    def _broadcast_event(self, job_id: str, data: Dict[str, Any]):
        if self._ws_broadcaster:
            try:
                coro = self._ws_broadcaster(job_id, data)
                if asyncio.iscoroutine(coro):
                    target_loop = self._loop
                    if target_loop and target_loop.is_running():
                        asyncio.run_coroutine_threadsafe(coro, target_loop)
                    else:
                        try:
                            current_loop = asyncio.get_running_loop()
                            if current_loop and current_loop.is_running():
                                asyncio.run_coroutine_threadsafe(coro, current_loop)
                        except RuntimeError:
                            pass
            except Exception:
                pass

    def _run_job_sync(self, req: ReconstructionConfigRequest, record: JobRecord):
        job_id = record.job_id
        job_folder = JOBS_DIR / job_id

        if record.cancelled:
            print(f"[JOB] Skipping execution for cancelled job: {job_id}")
            return

        # Ensure video_path points to the actual video file in the job directory
        if not record.video_path or not record.video_path.exists():
            for cand in [job_folder / "input.mp4", job_folder / record.video_filename]:
                if cand.exists():
                    record.video_path = cand
                    break
            else:
                cands = [f for f in job_folder.iterdir() if f.stem == "input" and f.suffix.lower() in ALLOWED_EXTENSIONS]
                if cands:
                    record.video_path = cands[0]

        record.status = "running"
        record.message = "Starting VEYRA reconstruction pipeline..."
        record.updated_at = time.time()
        self._save_job_meta(record)
        self._broadcast_event(job_id, {
            "event": "status_change",
            "job_id": job_id,
            "status": "running",
            "message": record.message,
        })

        def progress_callback(ev: ProgressEvent):
            record.stage_id = ev.stage_id
            record.stage_name = ev.stage_name
            record.stage_number = ev.stage_number
            record.total_stages = ev.total_stages
            record.progress = ev.progress
            record.message = ev.message
            record.metrics.update(ev.metrics)
            record.updated_at = time.time()
            self._save_job_meta(record)
            self._broadcast_event(job_id, ev.model_dump())

        def check_cancelled() -> bool:
            return record.cancelled

        cfg = Config(
            mode=req.mode,
            output_dir=job_folder,
            max_frames=req.max_frames,
            max_side=req.max_side,
            target=req.target.strip().lower() if req.target and req.target.strip() else "building",
            near_depth=req.near_depth,
            far_depth=req.far_depth,
            voxel_size=req.voxel_size,
            poisson_depth=req.poisson_depth,
            min_segment_conf=req.min_segment_conf,
            render_previews=req.render_previews,
            export_web_viewer=req.export_web_viewer,
            use_tsdf_fusion=True,
        )

        adapter = WebPipelineAdapter(
            cfg=cfg,
            job_id=job_id,
            progress_callback=progress_callback,
            is_cancelled=check_cancelled,
        )

        try:
            results = adapter.run(record.video_path)
            record.status = "completed"
            record.progress = 1.0
            record.message = "VEYRA reconstruction completed successfully."
            record.updated_at = time.time()

            # Record artifacts
            artifacts = {}
            if (job_folder / "scene.glb").exists():
                artifacts["scene_glb"] = "scene.glb"
            if (job_folder / "scene.obj").exists():
                artifacts["scene_obj"] = "scene.obj"
            if (job_folder / "scene.ply").exists():
                artifacts["scene_ply"] = "scene.ply"
            if (job_folder / "camera_poses.json").exists():
                artifacts["camera_poses"] = "camera_poses.json"
            if (job_folder / "reconstruction_metrics.json").exists():
                artifacts["reconstruction_metrics"] = "reconstruction_metrics.json"
            if (job_folder / "semantic_objects.json").exists():
                artifacts["semantic_objects"] = "semantic_objects.json"
            if (job_folder / "model.glb").exists():
                artifacts["glb"] = "model.glb"
            if (job_folder / "model.obj").exists():
                artifacts["obj"] = "model.obj"
            if (job_folder / "pointcloud.ply").exists():
                artifacts["ply"] = "pointcloud.ply"
            if (job_folder / "report.json").exists():
                artifacts["report"] = "report.json"
            if (job_folder / "viewer.html").exists():
                artifacts["viewer"] = "viewer.html"

            record.artifacts = artifacts
            self._save_job_meta(record)

            self._broadcast_event(job_id, {
                "event": "completed",
                "job_id": job_id,
                "status": "completed",
                "message": record.message,
                "metrics": record.metrics,
                "artifacts": record.artifacts,
            })

        except PipelineCancelledException:
            record.status = "cancelled"
            record.message = "Reconstruction was cancelled by user."
            record.updated_at = time.time()
            self._save_job_meta(record)
            self._broadcast_event(job_id, {
                "event": "cancelled",
                "job_id": job_id,
                "status": "cancelled",
                "message": record.message,
            })

        except PipelineExecutionError as e:
            record.status = "failed"
            record.message = e.details.what_happened
            record.error = e.details
            record.updated_at = time.time()
            self._save_job_meta(record)
            self._broadcast_event(job_id, {
                "event": "failed",
                "job_id": job_id,
                "status": "failed",
                "message": record.message,
                "error": e.details.model_dump(),
            })

        except Exception as e:
            tb = str(e)
            record.status = "failed"
            record.message = f"Unexpected error: {e}"
            record.error = JobErrorDetails(
                stage=record.stage_name or "Unknown",
                what_happened="Pipeline execution failed unexpectedly.",
                why=str(e),
                suggested_action="Review parameters and try again.",
                traceback_details=tb,
            )
            record.updated_at = time.time()
            self._save_job_meta(record)
            self._broadcast_event(job_id, {
                "event": "failed",
                "job_id": job_id,
                "status": "failed",
                "message": record.message,
                "error": record.error.model_dump(),
            })


# Global singleton manager instance
job_manager = JobManager()
