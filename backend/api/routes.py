"""REST and WebSocket API routes for VEYRA."""
import sys
import json
from pathlib import Path
from typing import Dict, Any, List, Optional

import torch
from fastapi import (
    APIRouter,
    UploadFile,
    File,
    HTTPException,
    WebSocket,
    WebSocketDisconnect,
    Query,
)
from fastapi.responses import FileResponse, JSONResponse

from backend.models.schemas import (
    ReconstructionConfigRequest,
    JobStatusResponse,
    SystemStatusResponse,
)
from backend.services.job_manager import job_manager, JOBS_DIR
from backend.api.websocket import ws_manager

router = APIRouter(prefix="/api")


@router.get("/system/status", response_model=SystemStatusResponse)
async def get_system_status():
    cuda_avail = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_avail else None
    cuda_version = torch.version.cuda if cuda_avail else None

    # Check local YOLO weights file
    base_dir = Path(__file__).resolve().parent.parent.parent
    yolo_exists = (base_dir / "yolo11x-seg.pt").exists()

    active_count = sum(1 for j in job_manager._jobs.values() if j.status in ("running", "queued"))

    return SystemStatusResponse(
        system_online=True,
        gpu_available=cuda_avail,
        gpu_name=gpu_name,
        cuda_version=cuda_version,
        torch_version=torch.__version__,
        python_version=sys.version.split()[0],
        backend_status="READY",
        models_ready={
            "yolo_segmentation": yolo_exists,
            "depth_anything_v2": True,
        },
        active_jobs_count=active_count,
    )


@router.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded.")

    content = await file.read()
    try:
        record = job_manager.create_job(file.filename, content)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return {
        "job_id": record.job_id,
        "filename": record.video_filename,
        "status": record.status,
        "video_metadata": record.video_metadata,
        "message": "Video uploaded successfully. Configure parameters and start reconstruction.",
    }


@router.post("/reconstruct")
async def start_reconstruction(req: ReconstructionConfigRequest):
    try:
        record = job_manager.start_reconstruction(req)
        return {
            "job_id": record.job_id,
            "status": record.status,
            "message": "Reconstruction job started in background.",
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to start reconstruction: {e}")


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    success = job_manager.cancel_job(job_id)
    if not success:
        raise HTTPException(status_code=400, detail="Job not found or not in cancellable state.")
    return {"job_id": job_id, "status": "cancelled", "message": "Reconstruction cancelled."}


@router.get("/jobs/latest/completed", response_model=JobStatusResponse)
async def get_latest_completed_job():
    completed_jobs = [
        j for j in job_manager._jobs.values()
        if j.status == "completed" and (JOBS_DIR / j.job_id / "model.glb").exists()
    ]
    if not completed_jobs:
        raise HTTPException(status_code=404, detail="No completed jobs found.")
    latest = max(completed_jobs, key=lambda j: j.updated_at)
    return latest.to_response()


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job_details(job_id: str):
    record = job_manager.get_job(job_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return record.to_response()


@router.get("/jobs/{job_id}/status")
async def get_job_status(job_id: str):
    record = job_manager.get_job(job_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return {
        "job_id": record.job_id,
        "status": record.status,
        "stage_id": record.stage_id,
        "stage_name": record.stage_name,
        "stage_number": record.stage_number,
        "progress": record.progress,
        "message": record.message,
        "metrics": record.metrics,
    }


@router.get("/jobs/{job_id}/report")
async def get_quality_report(job_id: str):
    job_folder = JOBS_DIR / job_id
    report_file = job_folder / "report.json"
    if not report_file.exists():
        # Check if legacy output or active job
        record = job_manager.get_job(job_id)
        if record and record.status in ("queued", "running"):
            return JSONResponse(status_code=202, content={"message": "Reconstruction in progress. Report not ready."})
        raise HTTPException(status_code=404, detail="Quality report not found for this job.")
    
    try:
        report_data = json.loads(report_file.read_text(encoding="utf-8"))
        return report_data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read report: {e}")


@router.get("/jobs/{job_id}/validation_report")
async def get_validation_report(job_id: str, video_hash: Optional[str] = Query(default=None)):
    job_folder = JOBS_DIR / job_id
    val_report_file = job_folder / "validation_report.json"
    if not val_report_file.exists():
        record = job_manager.get_job(job_id)
        if record and record.status in ("queued", "running"):
            return JSONResponse(status_code=202, content={"message": "Reconstruction in progress. Report not ready."})
        raise HTTPException(status_code=404, detail="Validation report not found for this job.")
    try:
        data = json.loads(val_report_file.read_text(encoding="utf-8"))
        if video_hash and data.get("input_hash") and data.get("input_hash") != video_hash:
            raise HTTPException(status_code=409, detail="Job isolation error: requested video hash does not match job.")
        return data
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read validation report: {e}")


@router.get("/jobs/{job_id}/validation")
async def get_reconstruction_validation(job_id: str, video_hash: Optional[str] = Query(default=None)):
    job_folder = JOBS_DIR / job_id
    val_file = job_folder / "reconstruction_validation.json"
    if not val_file.exists():
        record = job_manager.get_job(job_id)
        if record and record.status in ("queued", "running"):
            return JSONResponse(status_code=202, content={"message": "Reconstruction in progress. Validation not ready."})
        raise HTTPException(status_code=404, detail="Reconstruction validation results not found for this job.")
    try:
        val_data = json.loads(val_file.read_text(encoding="utf-8"))
        if video_hash and val_data.get("video_hash") and val_data.get("video_hash") != video_hash:
            raise HTTPException(status_code=409, detail="Job isolation error: requested video hash does not match job.")
        return val_data
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read validation results: {e}")


@router.get("/jobs/{job_id}/model/{filename}")
async def get_model_file(job_id: str, filename: str, video_hash: Optional[str] = Query(default=None), download: bool = Query(default=False)):
    safe_names = {
        "model.glb", "scene.glb",
        "model.obj", "scene.obj",
        "pointcloud.ply", "scene.ply",
        "viewer.html",
        "camera_poses.json", "semantic_objects.json",
        "reconstruction_metrics.json", "reconstruction_validation.json",
        "validation_report.json", "report.json"
    }
    if filename not in safe_names:
        raise HTTPException(status_code=400, detail=f"Access denied or invalid file '{filename}'.")

    file_path = JOBS_DIR / job_id / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail=f"File '{filename}' not found.")

    # Job isolation verification: verify video hash if requested
    if video_hash:
        record = job_manager.get_job(job_id)
        job_hash = ""
        if record and record.video_metadata:
            job_hash = record.video_metadata.get("sha256", "")
        if not job_hash:
            val_f = JOBS_DIR / job_id / "validation_report.json"
            if val_f.exists():
                try:
                    job_hash = json.loads(val_f.read_text(encoding="utf-8")).get("input_hash", "")
                except Exception:
                    pass
        if job_hash and job_hash != video_hash:
            raise HTTPException(status_code=409, detail="Job isolation error: requested video hash does not match job.")

    media_types = {
        "model.glb": "model/gltf-binary",
        "scene.glb": "model/gltf-binary",
        "model.obj": "text/plain",
        "scene.obj": "text/plain",
        "pointcloud.ply": "application/octet-stream",
        "scene.ply": "application/octet-stream",
        "viewer.html": "text/html",
        "camera_poses.json": "application/json",
        "semantic_objects.json": "application/json",
        "reconstruction_metrics.json": "application/json",
        "reconstruction_validation.json": "application/json",
        "validation_report.json": "application/json",
        "report.json": "application/json",
    }
    media_type = media_types.get(filename, "application/octet-stream")

    headers = {}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{job_id}_{filename}"'
    else:
        headers["Access-Control-Allow-Origin"] = "*"

    return FileResponse(path=file_path, media_type=media_type, headers=headers)



@router.get("/jobs/{job_id}/thumbnail")
async def get_video_thumbnail(job_id: str):
    thumb_path = JOBS_DIR / job_id / "thumbnail.jpg"
    if not thumb_path.exists():
        raise HTTPException(status_code=404, detail="Thumbnail not found.")
    return FileResponse(path=thumb_path, media_type="image/jpeg")


@router.get("/jobs/{job_id}/previews")
async def get_previews_list(job_id: str):
    job_folder = JOBS_DIR / job_id
    if not job_folder.exists():
        raise HTTPException(status_code=404, detail="Job folder not found.")
    
    turntable_previews = [p.name for p in sorted(job_folder.glob("preview_*.png"))]
    reproj_previews = [p.name for p in sorted(job_folder.glob("reprojection_preview_*.png"))]
    previews = turntable_previews + reproj_previews
    return {"job_id": job_id, "previews": previews}


@router.get("/jobs/{job_id}/preview/{filename}")
async def get_preview_image(job_id: str, filename: str):
    is_valid_preview = (
        (filename.startswith("preview_") or filename.startswith("reprojection_preview_"))
        and filename.endswith(".png")
    )
    if not is_valid_preview:
        raise HTTPException(status_code=400, detail="Invalid preview filename.")

    file_path = JOBS_DIR / job_id / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail=f"Preview '{filename}' not found.")

    return FileResponse(path=file_path, media_type="image/png")


@router.delete("/jobs/{job_id}")
async def delete_job_endpoint(job_id: str):
    success = job_manager.delete_job(job_id)
    if not success:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {"job_id": job_id, "deleted": True, "message": "Job and artifacts removed."}


@router.websocket("/ws/{job_id}")
async def websocket_endpoint(websocket: WebSocket, job_id: str):
    await ws_manager.connect(websocket, job_id)
    
    # Send current job status upon connection
    record = job_manager.get_job(job_id)
    if record:
        await websocket.send_text(json.dumps({
            "event": "connected",
            "job_id": job_id,
            "status": record.status,
            "stage_id": record.stage_id,
            "stage_name": record.stage_name,
            "stage_number": record.stage_number,
            "progress": record.progress,
            "message": record.message,
            "metrics": record.metrics,
            "artifacts": record.artifacts,
        }))

    try:
        while True:
            # Keep socket alive and receive client ping or commands
            data = await websocket.receive_text()
            try:
                cmd = json.loads(data)
                if cmd.get("action") == "ping":
                    await websocket.send_text(json.dumps({"event": "pong"}))
            except Exception:
                pass
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket, job_id)
    except Exception:
        ws_manager.disconnect(websocket, job_id)
