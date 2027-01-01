@echo off
setlocal
pushd "%~dp0..\.." || exit /b 1
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%~dp0Recover_BloodMotion.ps1"
popd
pause
