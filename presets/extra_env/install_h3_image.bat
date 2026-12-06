@echo off
setlocal EnableExtensions
cd /d "%~dp0..\.." || exit /b 1
set "H3_INTERACTIVE=1"
if not "%~1"=="" set "H3_INTERACTIVE=0"
set "FV_PYTHON=%CD%\.venv\Scripts\python.exe"
if not exist "%FV_PYTHON%" (
 echo FrameVision main environment missing. Run the core installer first.
 goto :failed
)
if not "%~1"=="" (
 "%FV_PYTHON%" "presets\extra_env\h3_image_install.py" %*
) else (
 echo.
 echo MiniMax H3 Image installation
 echo [1] Full local install - ComfyUI + W4A8 + NVFP4 encoder [large download]
 echo [2] Install / upgrade backend to CUDA 13 - keep existing checkpoints
 echo [3] Check main GUI dependencies only - use existing backend
 choice /C 123 /N /M "Select 1, 2 or 3: "
 if errorlevel 3 (
   "%FV_PYTHON%" "presets\extra_env\h3_image_install.py"
 ) else if errorlevel 2 (
   "%FV_PYTHON%" "presets\extra_env\h3_image_install.py" --backend
 ) else (
   "%FV_PYTHON%" "presets\extra_env\h3_image_install.py" --backend --models w4a8 --encoder nvfp4
 )
)
if errorlevel 1 goto :failed
 echo.
 echo Setup finished. Open Images in FrameVision.
 if "%H3_INTERACTIVE%"=="1" pause
 exit /b 0
:failed
 echo Setup failed. See messages above.
 if "%H3_INTERACTIVE%"=="1" pause
 exit /b 1
