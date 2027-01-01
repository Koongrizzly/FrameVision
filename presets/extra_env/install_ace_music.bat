@echo off
setlocal EnableExtensions DisableDelayedExpansion
echo ACE Music Flash - latest stable release updater
call "%~dp0resolve_powershell.cmd" || exit /b 1
if defined FV_ACE_VERSION goto confirmed
%FV_PS% -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_ace_music_backend.ps1"
goto result
:confirmed
%FV_PS% -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_ace_music_backend.ps1" -ConfirmedVersion "%FV_ACE_VERSION%"
:result
set "CODE=%ERRORLEVEL%"
echo Installer exit code: %CODE%
pause
exit /b %CODE%
