@echo off
setlocal
cd /d "%~dp0\..\.."
set "ROOT=%CD%"
set "BASE=%ROOT%\environments\beatsyncfx\Scripts\python.exe"
set "SEG=%ROOT%\environments\.segmentation\Scripts\python.exe"
if not exist "%BASE%" (
 echo BeatSync FX main portable Python environment is missing.
 echo Run BeatSyncFX\setup_windows.bat first, then try again.
 pause
 exit /b 1
)
if not exist "%SEG%" (
 echo Creating isolated optional segmentation environment...
 "%BASE%" -m venv "%ROOT%\environments\.segmentation"
 if errorlevel 1 goto failed
)
echo Installing MediaPipe and Pillow into the isolated environment...
 "%SEG%" -m pip install --disable-pip-version-check "mediapipe>=0.10.14,<0.11" "Pillow>=10,<13" "numpy>=1.26,<3"
if errorlevel 1 goto failed
echo.
echo Setup completed. The model is downloaded automatically on the first test.
pause
exit /b 0
:failed
echo Setup failed. Check your Python version and installer output.
pause
exit /b 1
