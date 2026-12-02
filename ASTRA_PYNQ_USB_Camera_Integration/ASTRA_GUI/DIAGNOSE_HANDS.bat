@echo off
cd /d "%~dp0"
echo Enter the CAMERA number you selected in ASTRA (0, 1, 2, etc.).
set /p camera="Camera index [0]: "
if "%camera%"=="" set camera=0
python diagnose_hand_tracking.py --camera %camera%
pause
