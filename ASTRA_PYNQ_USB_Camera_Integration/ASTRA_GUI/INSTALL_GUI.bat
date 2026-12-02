@echo off
cd /d "%~dp0"
echo [ASTRA] Installing the official MediaPipe hand-tracking SDK...
python -m pip install -r requirements.txt
if errorlevel 1 (
 echo [ERROR] Python dependencies did not install. Confirm Python 3.12 64-bit.
 pause
 exit /b 1
)
python -c "import mediapipe as mp; print('MediaPipe version:', mp.__version__)"
if errorlevel 1 (
 echo [ERROR] MediaPipe import failed.
 pause
 exit /b 1
)
echo [ASTRA] Fetching Google hand_landmarker.task model...
python download_hand_model.py
if errorlevel 1 (
 echo [ERROR] The hand tracker model is missing. Run REPAIR_HAND_TRACKING.bat.
 pause
 exit /b 1
)
echo [OK] Dependencies and model available. Start RUN_GUI.bat.
pause
