@echo off
setlocal
set "RUNNER="
pushd "%~dp0..\.." || exit /b 1
if not exist logs mkdir logs
for %%P in (".venv\Scripts\python.exe" ".venv\python.exe" ".env\Scripts\python.exe" "venv\Scripts\python.exe" "environments\.venv\Scripts\python.exe" "environments\.framevision\Scripts\python.exe" "python\python.exe" "runtime\python\python.exe" "python.exe") do (
 call :probe "%%~P"
 if defined RUNNER goto run
)
for /d %%D in (".*" "environments\*" "runtime\*") do (
 call :probe "%%~D\Scripts\python.exe"
 if defined RUNNER goto run
 call :probe "%%~D\python.exe"
 if defined RUNNER goto run
)
echo FrameVision Python with PySide6 unavailable. Open Production inside FrameVision.
pause
goto end
:probe
if not exist "%~1" exit /b
"%~1" -c "from PySide6 import QtWidgets" >nul 2>&1
if not errorlevel 1 set "RUNNER=%~1"
exit /b
:run
"%RUNNER%" -u "helpers\bloodmotion.py" 2>>logs\bloodmotion_start.log
if errorlevel 1 (
 echo Check logs\bloodmotion_start.log
 pause
)
:end
popd
