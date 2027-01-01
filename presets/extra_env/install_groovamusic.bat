@echo off
setlocal
cd /d "%~dp0..\.."
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0bootstrap.ps1"
if errorlevel 1 exit /b 1
if /i "%~1"=="bootstrap" exit /b 0
call "Start GroovaMusic.bat"
