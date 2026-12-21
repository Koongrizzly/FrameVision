@echo off
setlocal
cd /d "%~dp0..\.."
set "ROOT=%CD%"
set "UV_CACHE_DIR=%ROOT%\models\deformer-meta\uv-cache"
set "UV_PYTHON_INSTALL_DIR=%ROOT%\models\deformer-meta\python"
for %%U in ("%ROOT%\uv.exe" "%ROOT%\presets\bin\uv.exe" "%ROOT%\presets\bin\uv\uv.exe" "%ROOT%\presets\uv\uv.exe" "%ROOT%\runtime\uv\uv.exe" "%ROOT%\runtime\uv.exe" "%ROOT%\tools\uv.exe") do if not defined FV_UV if exist "%%~U" set "FV_UV=%%~U"
if not defined FV_UV for /f "delims=" %%U in ('where uv.exe 2^>nul') do if not defined FV_UV set "FV_UV=%%U"
if not defined FV_UV if exist "%ROOT%\presets" for /f "delims=" %%U in ('where /r "%ROOT%\presets" uv.exe 2^>nul') do if not defined FV_UV set "FV_UV=%%U"
if not defined FV_UV if exist "%ROOT%\runtime" for /f "delims=" %%U in ('where /r "%ROOT%\runtime" uv.exe 2^>nul') do if not defined FV_UV set "FV_UV=%%U"
if defined FV_UV goto uv
for %%P in ("%ROOT%\python.exe" "%ROOT%\python\python.exe" "%ROOT%\python_embeded\python.exe" "%ROOT%\python_embedded\python.exe" "%ROOT%\environments\.deformer\Scripts\python.exe" "%ROOT%\environments\.deformer\python.exe") do if exist "%%~P" (
  "%%~P" "%~dp0deformer-install.py" %*
  goto done
)
for /d %%D in ("%ROOT%\environments\*") do if exist "%%~D\Scripts\python.exe" (
  "%%~D\Scripts\python.exe" "%~dp0deformer-install.py" %*
  goto done
)
for /d %%D in ("%ROOT%\environments\*") do if exist "%%~D\python.exe" (
  "%%~D\python.exe" "%~dp0deformer-install.py" %*
  goto done
)
for %%P in ("%USERPROFILE%\miniconda3\python.exe" "%USERPROFILE%\anaconda3\python.exe" "%USERPROFILE%\miniforge3\python.exe" "%LOCALAPPDATA%\miniconda3\python.exe" "%PROGRAMDATA%\miniconda3\python.exe") do if exist "%%~P" (
  "%%~P" "%~dp0deformer-install.py" %*
  goto done
)
where conda.exe >nul 2>nul
if not errorlevel 1 (
  conda.exe run --no-capture-output -n base python "%~dp0deformer-install.py" %*
  goto done
)
echo No portable Python, UV or Conda found. Run deformer-install.py with FrameVision's Python.
exit /b 1
:uv
"%FV_UV%" run --no-project --managed-python --python 3.12 "%~dp0deformer-install.py" %*
:done
set "RESULT=%ERRORLEVEL%"
echo Installer exit code: %RESULT%
pause
exit /b %RESULT%
