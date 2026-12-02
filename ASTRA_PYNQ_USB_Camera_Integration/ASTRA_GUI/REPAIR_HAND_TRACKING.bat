@echo off
cd /d "%~dp0"
echo ASTRA hand tracking repair / dependency verification
python -m pip install -r requirements.txt
if errorlevel 1 goto failure
python download_hand_model.py
if errorlevel 1 goto failure
python diagnose_hand_tracking.py --check
if errorlevel 1 goto failure
echo [PASS] Hand tracking ready. Restart RUN_GUI.bat.
pause
exit /b 0
:failure
echo [FAIL] See error above. You may need to download hand_landmarker.task manually.
pause
exit /b 1
