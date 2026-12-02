@echo off
setlocal EnableExtensions
cd /d "%~dp0..\.." || exit /b 1
set "H3_INTERACTIVE=1"
if not "%~1"=="" set "H3_INTERACTIVE=0"
set "UV_CACHE_DIR=%CD%\temp\uv_cache"
set "UV_PYTHON_INSTALL_DIR=%CD%\environments\python"
set "UV_PYTHON_BIN_DIR=%CD%\environments\python_bin"
set "UV_NO_PROGRESS=1"
set "UV_PYTHON_PREFERENCE=only-managed"
if not exist "temp" mkdir "temp" || goto :failed
if not exist "presets\extra_env\uv.exe" (
 echo Downloading portable uv bootstrap...
 curl.exe -fL --retry 3 "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" -o "temp\uv.zip" || goto :failed
 tar.exe -xf "temp\uv.zip" -C "presets\extra_env" || goto :failed
)
"presets\extra_env\uv.exe" python install 3.11 || goto :failed
if not exist "environments\h3_image_gui\Scripts\python.exe" (
 "presets\extra_env\uv.exe" venv --python 3.11 "environments\h3_image_gui" || goto :failed
)
"presets\extra_env\uv.exe" pip install --python "environments\h3_image_gui\Scripts\python.exe" -r "presets\extra_env\requirements_h3_image_gui.txt" || goto :failed
echo Checking GUI dependencies...
"environments\h3_image_gui\Scripts\python.exe" -c "from PIL import Image, ImageOps, ImageFilter, ImageEnhance; print('Pillow ready')" || goto :failed
if not "%~1"=="" (
 "environments\h3_image_gui\Scripts\python.exe" "presets\extra_env\h3_image_install.py" %*
) else (
 echo.
 echo MiniMax H3 Image installation
 echo [1] Full local install - ComfyUI + W4A8 + NVFP4 encoder [large download]
 echo [2] Install / upgrade backend to CUDA 13 - keep existing checkpoints
 echo [3] GUI only - connect to an existing backend
 choice /C 123 /N /M "Select 1, 2 or 3: "
 if errorlevel 3 (
   "environments\h3_image_gui\Scripts\python.exe" "presets\extra_env\h3_image_install.py"
 ) else if errorlevel 2 (
   "environments\h3_image_gui\Scripts\python.exe" "presets\extra_env\h3_image_install.py" --backend
 ) else (
   "environments\h3_image_gui\Scripts\python.exe" "presets\extra_env\h3_image_install.py" --backend --models w4a8 --encoder nvfp4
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
