"""Main FastAPI application entry point for VEYRA."""
import asyncio
import shutil
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from backend.api.routes import router
from backend.api.websocket import ws_manager
from backend.services.job_manager import job_manager, JOBS_DIR, JobRecord

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"


def init_sample_job():
    """If output/ exists with a model.glb, seed a pre-computed sample job for immediate inspection."""
    output_dir = BASE_DIR / "output"
    sample_job_dir = JOBS_DIR / "sample_car"
    
    if (output_dir / "model.glb").exists() and not sample_job_dir.exists():
        sample_job_dir.mkdir(parents=True, exist_ok=True)
        # Copy or link existing artifacts
        for item in output_dir.iterdir():
            if item.is_file() and not item.name.startswith("."):
                dest = sample_job_dir / item.name
                if not dest.exists():
                    shutil.copy2(item, dest)
        
        # Check if sample video exists
        sample_vid = BASE_DIR / "sample_car.mp4"
        if sample_vid.exists() and not (sample_job_dir / "input.mp4").exists():
            shutil.copy2(sample_vid, sample_job_dir / "input.mp4")

        # Create record
        rec = JobRecord(
            job_id="sample_car",
            video_path=sample_job_dir / "input.mp4",
            video_filename="sample_car.mp4",
        )
        rec.status = "completed"
        rec.progress = 1.0
        rec.message = "Pre-computed baseline model loaded."
        rec.artifacts = {
            "glb": "model.glb",
            "obj": "model.obj",
            "ply": "pointcloud.ply",
            "report": "report.json",
        }
        if (sample_job_dir / "viewer.html").exists():
            rec.artifacts["viewer"] = "viewer.html"

        job_manager._jobs["sample_car"] = rec
        job_manager._save_job_meta(rec)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Wire loop and WebSocket broadcasting to JobManager
    try:
        job_manager.set_loop(asyncio.get_running_loop())
    except Exception:
        pass
    job_manager.set_ws_broadcaster(ws_manager.broadcast_to_job)
    try:
        init_sample_job()
    except Exception as e:
        print(f"Sample job init note: {e}")
    
    print("""
========================================
              VEYRA
       Reality, Reconstructed.
========================================
AI Spatial Reconstruction Engine
Status: Ready
""")
    yield


app = FastAPI(
    title="VEYRA: AI Spatial Reconstruction Engine",
    description="Reality, Reconstructed. Professional AI and Computer Vision platform for video-to-3D reconstruction.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cache-Control: prevent browser from caching JS and HTML assets during active development
@app.middleware("http")
async def add_no_cache_headers(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response

# Include API Router
app.include_router(router)

# Mount Frontend static files
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/")
    async def serve_index():
        return FileResponse(FRONTEND_DIR / "index.html")

    @app.get("/model/{job_id}")
    async def serve_model_viewer(job_id: str):
        model_page = FRONTEND_DIR / "model.html"
        if model_page.exists():
            return FileResponse(model_page)
        return FileResponse(FRONTEND_DIR / "index.html")

    # Fallback to index.html for client routing
    @app.get("/{full_path:path}")
    async def catch_all(full_path: str):
        requested = FRONTEND_DIR / full_path
        if requested.is_file():
            return FileResponse(requested)
        return FileResponse(FRONTEND_DIR / "index.html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
