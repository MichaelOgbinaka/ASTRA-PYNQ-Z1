@echo off
setlocal
cd /d "%~dp0"
echo ====================================
echo ASTRA - Automatic Model Setup + GUI
echo ====================================
python -u astra_model_setup.py
if errorlevel 1 (
 echo.
 echo Setup failed. Read the error above. Nothing changed on PYNQ-Z1.
 pause
 exit /b 1
)
echo.
echo Launching ASTRA GUI...
python astra_gui.py
if errorlevel 1 (
 echo ASTRA GUI encountered an error.
 pause
)
