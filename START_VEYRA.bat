@echo off
title VEYRA — Reality, Reconstructed.
cd /d "%~dp0"
echo ===================================================
echo   VEYRA: Reality, Reconstructed.
echo   AI Spatial Reconstruction Engine
echo ===================================================
echo.
echo [1/3] Activating virtual environment...
call .venv\Scripts\activate

echo [2/3] Opening VEYRA Web UI in default browser...
start http://localhost:8000

echo [3/3] Starting full-stack server on http://localhost:8000 ...
echo (Press Ctrl+C to stop server)
echo.
.venv\Scripts\python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
pause
