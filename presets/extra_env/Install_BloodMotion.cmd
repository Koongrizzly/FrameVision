@echo off
setlocal
pushd "%~dp0..\.." || exit /b 1
if not exist logs mkdir logs
if not exist helpers\bloodmotion.py (
 echo Extract this ZIP in the FrameVision root next to helpers and presets.
 goto done
)
for %%P in (".venv\python.exe" ".venv\Scripts\python.exe" ".env\Scripts\python.exe" "venv\Scripts\python.exe" "environments\.venv\Scripts\python.exe" "environments\.framevision\Scripts\python.exe" "python\python.exe" "runtime\python\python.exe" "python.exe") do if exist "%%~P" (
 set "RUNNER=%%~P"
 goto run
)
for /d %%D in (".*" "environments\*" "runtime\*") do (
 if exist "%%~D\Scripts\python.exe" (
  set "RUNNER=%%~D\Scripts\python.exe"
  goto run
 )
 if exist "%%~D\python.exe" (
  set "RUNNER=%%~D\python.exe"
  goto run
 )
)
echo No FrameVision interpreter found.>>logs\bloodmotion_install.log
echo Cannot find FrameVision Python. Run this from the installed FrameVision folder.
goto done
:run
echo Using "%RUNNER%"
"%RUNNER%" -I -u "presets\extra_env\bloodmotion_install.py" %*
if errorlevel 1 echo Installation stopped. Check logs\bloodmotion_install.log
:done
popd
pause
