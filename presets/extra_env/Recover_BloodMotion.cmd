@echo off
setlocal
call "%~dp0resolve_powershell.cmd" || exit /b 1
pushd "%~dp0..\.." || exit /b 1
%FV_PS% -NoProfile -ExecutionPolicy Bypass -File "%~dp0Recover_BloodMotion.ps1"
popd
pause
