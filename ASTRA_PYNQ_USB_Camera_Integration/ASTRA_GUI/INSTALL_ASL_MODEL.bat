@echo off
cd /d "%~dp0"
python -m pip install -r requirements_asl_model.txt
if errorlevel 1 (echo Dependency install failed & pause & exit /b 1)
python download_asl_model.py
if errorlevel 1 (echo Model download failed. You may copy the .pt file manually. & pause & exit /b 1)
echo Done. Run RUN_GUI.bat.
pause
