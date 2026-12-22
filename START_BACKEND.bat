@echo off
title VEYRA Backend Server
cd /d "%~dp0"
echo ===================================================
echo   VEYRA: Reality, Reconstructed.
echo   AI Spatial Reconstruction Engine Backend
echo ===================================================
echo Activating Python virtual environment...
call .venv\Scripts\activate
echo Starting FastAPI application with Uvicorn on http://localhost:8000 ...
.venv\Scripts\python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
pause
