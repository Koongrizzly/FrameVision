@echo off
setlocal EnableExtensions DisableDelayedExpansion
echo ACE Music Flash - latest stable release updater
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_ace_music_backend.ps1"
set "CODE=%ERRORLEVEL%"
echo Installer exit code: %CODE%
pause
exit /b %CODE%
