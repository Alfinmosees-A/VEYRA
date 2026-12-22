@echo off
setlocal
python --version
python -m pip install --upgrade pip setuptools wheel
if errorlevel 1 exit /b 1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 exit /b 1
pip install -r requirements.txt
if errorlevel 1 exit /b 1
python scripts\check_environment.py
endlocal
