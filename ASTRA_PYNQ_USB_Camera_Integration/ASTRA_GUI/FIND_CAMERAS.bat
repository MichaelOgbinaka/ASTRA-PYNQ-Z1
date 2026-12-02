@echo off
cd /d "%~dp0"
echo Close ASTRA and Zoom/Teams before this check.
python astra_camera_probe.py --max-index 5
pause
