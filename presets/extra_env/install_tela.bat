@echo off
setlocal
cd /d "%~dp0\..\.."
set "FV_PY="
set "FV_OPTS="
rem Accept the runtime-only option directly or after an explicit Python path.
if /i "%~1"=="--runtime-only" (
 set "FV_OPTS=--runtime-only %2 %3 %4"
) else if /i "%~1"=="--latest" (
 set "FV_OPTS=--latest %2 %3 %4"
) else (
 set "FV_PY=%~1"
 set "FV_OPTS=%2 %3 %4"
)
rem On an existing installation, double-click updates the engine only.
if "%~1"=="" if exist "models\tela\version.txt" set "FV_OPTS=--runtime-only"
if not defined FV_PY if exist "environments\miniconda3\python.exe" set "FV_PY=environments\miniconda3\python.exe"
if not defined FV_PY for /d %%D in (environments\*) do if not defined FV_PY if exist "%%D\python.exe" set "FV_PY=%%D\python.exe"
if not defined FV_PY (
 echo FrameVision portable Python not found. Pass its full path as the first argument.
 exit /b 1
)
if not exist "%FV_PY%" (
 echo Portable Python not found: %FV_PY%
 exit /b 1
)
"%FV_PY%" -u runtime\fv_tela\backend.py --install-log %FV_OPTS%
exit /b %errorlevel%
