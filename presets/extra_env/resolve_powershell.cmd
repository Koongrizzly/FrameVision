@echo off
rem Caller uses setlocal so PATH changes only affect setup.
set "FV_PS="
for %%S in (powershell.exe pwsh.exe) do if not defined FV_PS if not "%%~$PATH:S"=="" set "FV_PS=%%S"
if defined FV_PS exit /b 0
set "FV_PS_DIR=%~dp0..\bin\PowerShell"
if exist "%FV_PS_DIR%\pwsh.exe" goto portable

:download
setlocal DisableDelayedExpansion
set "VERSION=7.7.1"
set "SHA256=8F4C3878C8DA9A5A599C23294FD585AB3C4269A4EC140CF18B7904CDCA132A48"
set "STAGE=%FV_PS_DIR%.stage-%RANDOM%-%RANDOM%"
mkdir "%STAGE%" || exit /b 1
echo Downloading portable PowerShell %VERSION% for Windows x64...
curl.exe -fsSL --retry 2 -o "%STAGE%\shell.zip" "https://github.com/PowerShell/PowerShell/releases/download/v%VERSION%/PowerShell-%VERSION%-win-x64.zip" || goto failed
certutil.exe -hashfile "%STAGE%\shell.zip" SHA256 | findstr.exe /ix "%SHA256%" >nul || goto failed
mkdir "%STAGE%\runtime" || goto failed
tar.exe -xf "%STAGE%\shell.zip" -C "%STAGE%\runtime" || goto failed
"%STAGE%\runtime\pwsh.exe" -NoProfile -NonInteractive -Command "exit 0" || goto failed
if exist "%FV_PS_DIR%" goto failed
move "%STAGE%\runtime" "%FV_PS_DIR%" >nul || goto failed
del "%STAGE%\shell.zip"
rd "%STAGE%"
endlocal
:portable
set "PATH=%FV_PS_DIR%;%PATH%"
set "FV_PS=pwsh.exe"
exit /b 0

:failed
echo Portable PowerShell setup failed. Inspect "%STAGE%" and retry this installer.
exit /b 1
