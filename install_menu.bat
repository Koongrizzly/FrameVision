@echo off
setlocal EnableExtensions
set "FV_JOB="
if /i "%~1"=="--gui-core" set "FV_JOB=core"
if /i "%~1"=="--gui-cuda" set "FV_JOB=cuda"
set "ROOT=%~dp0"
set "FV_INSTALL_ROOT=%ROOT%"
cd /d "%ROOT%"
if not exist "%ROOT%logs\" mkdir "%ROOT%logs"
set "FV_INSTALL_LOG=%ROOT%logs\install.log"
>>"%FV_INSTALL_LOG%" echo ===== Installer entered %DATE% %TIME% =====
if errorlevel 1 (
  echo ERROR: Cannot write install log: "%FV_INSTALL_LOG%"
  if not defined FV_JOB pause
  exit /b 1
)
>>"%FV_INSTALL_LOG%" echo Root: "%ROOT%"
set "PIP_LOG=%FV_INSTALL_LOG%"
set "PYTHONUNBUFFERED=1"
if /I "%~1"=="--full-upgrade" set "FV_FULL_UPGRADE=1"

if defined FV_JOB goto menu
if defined FV_FULL_UPGRADE goto menu
if /I "%~1"=="--console" goto menu
if not exist "scripts\installer_gui.py" goto menu
set "FV_GUI=environments\installer\Scripts\python.exe"
if exist "%FV_GUI%" (
  "%FV_GUI%" -c "from PySide6 import QtWidgets" >nul 2>nul
  if not errorlevel 1 goto launch_gui
)
echo Preparing the FrameVision setup window for first use...
call :ensure_python || goto gui_fallback
%PYTHON% -m venv environments\installer || goto gui_fallback
"%FV_GUI%" -m pip install --only-binary=:all: PySide6-Essentials==6.7.2 || goto gui_fallback
:launch_gui
"%FV_GUI%" -u scripts\installer_gui.py
if not errorlevel 1 exit /b 0
:gui_fallback
echo Graphical setup unavailable. Opening the original console installer.
pause
goto menu

:logged_externals
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Continue'; & (Join-Path $env:FV_INSTALL_ROOT '.venv\Scripts\python.exe') -u (Join-Path $env:FV_INSTALL_ROOT 'scripts\download_externals.py') --all 2>&1 | ForEach-Object { $line=$_.ToString(); Write-Host $line; Add-Content -LiteralPath $env:FV_INSTALL_LOG -Value $line -Encoding UTF8 }; exit $LASTEXITCODE"
set "FV_EXTERNAL_RC=%ERRORLEVEL%"
>>"%FV_INSTALL_LOG%" echo External downloads exit code: %FV_EXTERNAL_RC%
exit /b %FV_EXTERNAL_RC%

:menu
REM ===== [FRAMEVISION TOOL LINK - DO NOT REMOVE] =====
REM Create a 'bin' junction that points to 'presets\bin' so legacy code
REM looking for ROOT\bin\ffmpeg.exe etc. still works without duplicating files.

set "TOOLREAL=%ROOT%presets\bin"
set "TOOLLINK=%ROOT%bin"

if exist "%TOOLREAL%" (
    REM If there's already a real folder at bin (like leftover copied EXEs), leave it.
    REM If it does NOT exist but a link is needed, create a junction.
    if not exist "%TOOLLINK%" (
        REM mklink /J requires admin (or Developer Mode). It creates a directory junction.
        mklink /J "%TOOLLINK%" "%TOOLREAL%"
    )
)
REM ===== [END FRAMEVISION TOOL LINK] =====
rem --- initialize ANSI colors (works on Windows 10+ / Windows Terminal) ---
for /F "delims=#" %%A in ('"prompt #$E# & for %%B in (1) do rem"') do set "ESC=%%A"
set "RST=%ESC%[0m"
set "BOLD=%ESC%[1m"
set "DIM=%ESC%[2m"
set "TITLE=%ESC%[95m"
set "ITEM=%ESC%[96m"
set "NOTE=%ESC%[93m"
set "GRAY=%ESC%[90m"
set "BLUE=%ESC%[34m"
set "GREEN=%ESC%[32m"
set "RED=%ESC%[31m"
set "YELLOW=%ESC%[33m"
set "MAGENTA=%ESC%[35m"
set "CYAN=%ESC%[36m"
set "WHITE=%ESC%[37m"
set "BRIGHT_RED=%ESC%[91m"
set "BRIGHT_GREEN=%ESC%[92m"
set "BRIGHT_YELLOW=%ESC%[93m"
set "BRIGHT_BLUE=%ESC%[94m"
set "BRIGHT_MAGENTA=%ESC%[95m"
set "BRIGHT_CYAN=%ESC%[96m"
set "BRIGHT_WHITE=%ESC%[97m"
set "ORANGE=%ESC%[38;5;208m"
set "PINK=%ESC%[38;5;205m"
set "PURPLE=%ESC%[38;5;141m"
set "TEAL=%ESC%[38;5;37m"
set "LIME=%ESC%[38;5;154m"

if defined FV_JOB (
  if not exist framevision_run.py (echo Missing required file: framevision_run.py & goto pip_fail)
  if not exist requirements-core.txt (echo Missing required file: requirements-core.txt & goto pip_fail)
  if not exist scripts\download_externals.py (echo Missing required file: scripts\download_externals.py & goto pip_fail)
  if "%FV_JOB%"=="cuda" (
    if not exist requirements-gpu.txt (echo Missing required file: requirements-gpu.txt & goto pip_fail)
    if not exist presets\extra_env\release_upgrade.py (echo Missing required file: presets\extra_env\release_upgrade.py & goto pip_fail)
    if not exist runtime\sdcli_tools.py (echo Missing required file: runtime\sdcli_tools.py & goto pip_fail)
    goto cuda
  )
  goto core
)
if defined FV_FULL_UPGRADE (
  set "FV_FULL_UPGRADE="
  >>"%FV_INSTALL_LOG%" echo Automatic option 3 selected for v2.6 upgrade.
  goto cuda
)

if defined _SKIPCLS (set "_SKIPCLS=") else (cls)
echo.
echo %TITLE%==============================================%RST%
echo %BOLD%            FrameVision Installer%RST%
echo %TITLE%==============================================%RST%
echo.
echo %ITEM% 1^)  Check requirements and disk space
echo %RST%      Runs preflight checks (Python, Git, FFmpeg, GPU/driver)
echo %RST%      and estimates storage needed. 
echo %BLUE%      Can create Venv and installs Python on path
echo.
echo %ITEM% 2^)  Core install/update %ORANGE%(resets the app, this isn't a real install)%RST%
echo %RST%      Creates/updates .venv and installs FrameVision or removes old models that are no longer used.
echo %BLUE%      Good for a quick repair when the app no longer starts or a model was removed by the developper.
echo. 
echo %ITEM% 3^)  Full install %ORANGE%(CUDA GPU)
echo %RST%      Installs the app plus CUDA-enabled dependencies and the smaller models
echo %BLUE%      Built for RTX 30XX and above GPUs. 8-12 gig Vram or more is advised 
echo.
echo %ITEM% 4^)  Exit
echo. %RST%

echo Install log: "%FV_INSTALL_LOG%"
choice /C 1234 /N /M "Choose an option [1-4]: "
set "CHOICE=%ERRORLEVEL%"
>>"%FV_INSTALL_LOG%" echo Menu choice: %CHOICE% at %DATE% %TIME%
echo.

if "%CHOICE%"=="1" goto check
if "%CHOICE%"=="2" goto core
if "%CHOICE%"=="3" goto cuda
if "%CHOICE%"=="4" goto end
:invalid_choice
echo.
echo %BRIGHT_YELLOW%Invalid selection or CHOICE error. Returning to menu...%RST%
echo.
timeout /t 2 >nul
goto menu

:ensure_aria2
rem Provision the portable downloader before Python or any package installer.
if exist "%ROOT%presets\bin\aria2c.exe" exit /b 0
powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%presets\extra_env\installer_download.ps1" -BootstrapOnly -AppRoot "%ROOT%."
if errorlevel 1 echo [WARN] aria2c setup failed. Direct downloads will use the Windows fallback.
exit /b 0

:download_installer_file
powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%presets\extra_env\installer_download.ps1" -Url "%~1" -Destination "%~2" -AppRoot "%ROOT%."
exit /b %ERRORLEVEL%

:ensure_python
>>"%FV_INSTALL_LOG%" echo [%DATE% %TIME%] ensure_python
call :ensure_aria2
rem Ensure a REAL Python is available (not MS Store alias). Auto-install if missing.
set "PYTHON="

rem Prefer Python Launcher with explicit versions (verify it actually runs)
for %%V in (3.12 3.11 3.10) do if not defined PYTHON (
  py -%%V -c "import sys;print(1)" >nul 2>nul && set "PYTHON=py -%%V"
)

rem Fallback to python.exe on PATH, but reject the Microsoft Store alias under WindowsApps
if not defined PYTHON (
  for /f "delims=" %%P in ('where python 2^>nul') do (
    echo %%P | find /I "\WindowsApps\python.exe" >nul
    if errorlevel 1 (
      rem Not the Windows Store alias; verify it runs
      python -c "import sys;print(1)" >nul 2>nul && set "PYTHON=python"
    )
  )
)

if defined PYTHON exit /b 0

echo Python not found or alias detected. Attempting automatic install of Python 3.11...
call :_install_python_311

rem Re-detect after install
set "PYTHON="
for %%V in (3.12 3.11 3.10) do if not defined PYTHON (
  py -%%V -c "import sys;print(1)" >nul 2>nul && set "PYTHON=py -%%V"
)
if not defined PYTHON (
  for /f "delims=" %%P in ('where python 2^>nul') do (
    echo %%P | find /I "\WindowsApps\python.exe" >nul
    if errorlevel 1 (
      python -c "import sys;print(1)" >nul 2>nul && set "PYTHON=python"
    )
  )
)

if defined PYTHON (
  echo Python is now available.
  exit /b 0
) else (
  echo Failed to install Python automatically. Please install Python 3.11+ and re-run.
  exit /b 1
)
:_install_python_311
rem Decide arch: AMD64, ARM64, or x86
set "ARCH=%PROCESSOR_ARCHITECTURE%"
if /I "%ARCH%"=="AMD64" (set "PY_FILE=python-3.11.9-amd64.exe") ^
else if /I "%ARCH%"=="ARM64" (set "PY_FILE=python-3.11.9-arm64.exe") ^
else (set "PY_FILE=python-3.11.9.exe")
set "PY_URL=https://www.python.org/ftp/python/3.11.9/%PY_FILE%"
set "PY_TMP=%TEMP%\%PY_FILE%"

rem Try winget first
winget --version >nul 2>nul
if not errorlevel 1 (
  echo Installing via winget...
  winget install -e --id Python.Python.3.11 --silent --accept-source-agreements --accept-package-agreements
  if not errorlevel 1 (
    echo winget install initiated.
    rem Give a moment then return
    timeout /t 3 >nul
    exit /b 0
  )
)

rem Fallback: download from python.org and run silent installer (requires elevation for AllUsers)
echo Downloading %PY_FILE% from python.org ...
call :download_installer_file "%PY_URL%" "%PY_TMP%"
if errorlevel 1 (
  echo Download failed.
  exit /b 1
)

echo Running Python installer (silent)...
set "PY_ARGS=/quiet InstallAllUsers=1 PrependPath=1 Include_test=0 Include_launcher=1 SimpleInstall=1"
powershell -NoProfile -Command "Start-Process -FilePath '%PY_TMP%' -ArgumentList '%PY_ARGS%' -Verb runAs -Wait"
del /q "%PY_TMP%" >nul 2>nul
exit /b 0

:ensure_git
>>"%FV_INSTALL_LOG%" echo [%DATE% %TIME%] ensure_git
rem Ensure Git for Windows is available. Auto-install if missing.
call :_detect_git && exit /b 0

echo Git not found. Attempting automatic install of Git for Windows...
call :_install_git

rem Re-detect after install (also tries common install locations and temporarily patches PATH)
call :_detect_git && (
  echo Git is now available.
  exit /b 0
)

rem Only fail if Git is still not detectable after install attempt
exit /b 1

:_detect_git
rem Detect git.exe via PATH or common install locations; if found, ensure it is usable in this session.
where git >nul 2>nul && exit /b 0

set "GIT_CAND="
if exist "%ProgramFiles%\Git\cmd\git.exe" set "GIT_CAND=%ProgramFiles%\Git\cmd"
if not defined GIT_CAND if exist "%ProgramFiles(x86)%\Git\cmd\git.exe" set "GIT_CAND=%ProgramFiles(x86)%\Git\cmd"
if not defined GIT_CAND if exist "%LocalAppData%\Programs\Git\cmd\git.exe" set "GIT_CAND=%LocalAppData%\Programs\Git\cmd"

if defined GIT_CAND (
  set "PATH=%GIT_CAND%;%PATH%"
  where git >nul 2>nul && exit /b 0
)

exit /b 1

:_install_git
rem Decide arch: AMD64, ARM64, or x86
set "ARCH=%PROCESSOR_ARCHITECTURE%"
if /I "%ARCH%"=="AMD64" (set "GIT_FILE=Git-64-bit.exe") ^
else if /I "%ARCH%"=="ARM64" (set "GIT_FILE=Git-arm64.exe") ^
else (set "GIT_FILE=Git-32-bit.exe")
set "GIT_URL=https://github.com/git-for-windows/git/releases/latest/download/%GIT_FILE%"
set "GIT_TMP=%TEMP%\%GIT_FILE%"

rem Try winget first
winget --version >nul 2>nul
if not errorlevel 1 (
  echo Installing Git via winget...
  winget install -e --id Git.Git --silent --accept-source-agreements --accept-package-agreements
  if not errorlevel 1 (
    timeout /t 3 >nul
    exit /b 0
  )
)

rem Fallback: download the latest Git for Windows installer from GitHub and run silently (requires elevation)
echo Downloading %GIT_FILE% from Git for Windows (GitHub)...
call :download_installer_file "%GIT_URL%" "%GIT_TMP%"
if errorlevel 1 exit /b 1

echo Running Git installer (silent)...
set "GIT_ARGS=/VERYSILENT /NORESTART /SUPPRESSMSGBOXES"
powershell -NoProfile -Command "Start-Process -FilePath '%GIT_TMP%' -ArgumentList '%GIT_ARGS%' -Verb runAs -Wait"
del /q "%GIT_TMP%" >nul 2>nul
exit /b 0

:ensure_conda
>>"%FV_INSTALL_LOG%" echo [%DATE% %TIME%] ensure_conda
rem Ensure Conda is available for optional AI model installers. This does NOT replace the main .venv app install.
call :_detect_conda && exit /b 0

echo.
echo Local FrameVision Conda was not found.
echo Some optional AI model installers use Conda environments.
choice /C YN /N /M "Install Miniconda now? [Y/N]: "
if errorlevel 2 (
  echo Conda skipped. Some optional installers may not work until Miniconda is installed.
  exit /b 0
)

call :_install_miniconda
call :_detect_conda && (
  echo Conda is now available.
  exit /b 0
)

echo Failed to install Miniconda automatically.
echo Some optional installers may not work until Miniconda is installed manually.
exit /b 1

:_detect_conda
rem Detect only FrameVision-local Miniconda installations.
set "CONDA_BAT="
set "CONDA_EXE="

if exist "%ROOT%environments\miniconda\condabin\conda.bat" (
  set "CONDA_BAT=%ROOT%environments\miniconda\condabin\conda.bat"
  set "PATH=%ROOT%environments\miniconda\condabin;%ROOT%environments\miniconda\Scripts;%ROOT%environments\miniconda;%PATH%"
  exit /b 0
)

rem Reuse previous presets/bin installation without relocating it.
if exist "%ROOT%presets\bin\miniconda\condabin\conda.bat" (
  set "CONDA_BAT=%ROOT%presets\bin\miniconda\condabin\conda.bat"
  set "PATH=%ROOT%presets\bin\miniconda\condabin;%ROOT%presets\bin\miniconda\Scripts;%ROOT%presets\bin\miniconda;%PATH%"
  exit /b 0
)

rem Reuse legacy local Miniconda without moving its installed files.
if exist "%ROOT%tools\miniconda3\condabin\conda.bat" (
  set "CONDA_BAT=%ROOT%tools\miniconda3\condabin\conda.bat"
  set "PATH=%ROOT%tools\miniconda3\condabin;%ROOT%tools\miniconda3\Scripts;%ROOT%tools\miniconda3;%PATH%"
  exit /b 0
)

rem Do not use user/system Conda or search Windows PATH.
exit /b 1

:_install_miniconda
>>"%FV_INSTALL_LOG%" echo [%DATE% %TIME%] _install_miniconda
rem Installs Miniconda locally inside FrameVision environments\miniconda with minimal clicks.
set "CONDA_DIR=%ROOT%environments\miniconda"
set "CONDA_TMP=%TEMP%\Miniconda3-latest-Windows-x86_64.exe"
set "CONDA_URL=https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe"

if /I not "%PROCESSOR_ARCHITECTURE%"=="AMD64" (
  echo Automatic Miniconda install currently supports 64-bit Windows x86_64 only.
  echo Please install Miniconda manually for this CPU architecture.
  exit /b 1
)

if exist "%CONDA_DIR%\condabin\conda.bat" exit /b 0

if not exist "%ROOT%environments" mkdir "%ROOT%environments" >nul 2>nul

echo Downloading Miniconda...
call :download_installer_file "%CONDA_URL%" "%CONDA_TMP%"
if errorlevel 1 exit /b 1

echo Installing Miniconda locally to: %CONDA_DIR%
echo This can take a few minutes...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$p='%CONDA_TMP%'; $d='%CONDA_DIR%'; $args=@('/InstallationType=JustMe','/RegisterPython=0','/AddToPath=0','/S',('/D=' + $d)); $proc=Start-Process -FilePath $p -ArgumentList $args -Wait -PassThru; exit $proc.ExitCode"
set "CONDA_INSTALL_RC=%ERRORLEVEL%"
del /q "%CONDA_TMP%" >nul 2>nul
if not "%CONDA_INSTALL_RC%"=="0" exit /b %CONDA_INSTALL_RC%

exit /b 0

:ensure_venv
>>"%FV_INSTALL_LOG%" echo [%DATE% %TIME%] ensure_venv
rem If a usable .venv already exists, do not try to create it again.
rem Important: use exit /b 0 instead of goto :eof so stale ERRORLEVEL values
rem cannot make callers think venv creation failed.
if exist ".venv\Scripts\python.exe" (
  echo .venv already present.
  exit /b 0
)

rem If the folder exists already, leave it alone. This avoids repair/reset
rem failing because Python tries to recreate an existing/locked environment.
if exist ".venv" (
  if defined FV_JOB (echo Incomplete .venv - missing Scripts\python.exe & exit /b 1)
  echo .venv folder already exists; skipping venv creation.
  exit /b 0
)

echo Creating virtual environment...
call :ensure_python || exit /b 1
%PYTHON% -m venv .venv
if errorlevel 1 goto venv_fail
echo Venv created.
exit /b 0
:venv_fail
echo Failed to create virtual environment.
exit /b 1

:pip_upgrade
if exist ".venv\Scripts\python.exe" call ".venv\Scripts\python.exe" -m pip install --upgrade pip
if exist ".venv\Scripts\python.exe" call ".venv\Scripts\python.exe" -m pip install --prefer-binary pygame==2.6.* || exit /b 1
if exist ".venv\Scripts\python.exe" call ".venv\Scripts\python.exe" -m pip install --prefer-binary pymunk==6.10.* || exit /b 1
rem if exist ".venv\Scripts\python.exe" call ".venv\Scripts\python.exe" -m pip install --no-cache-dir --upgrade mutagen
REM --- Audio engine (for realtime mixing/crossfade) ---
if exist ".venv\Scripts\python.exe" call ".venv\Scripts\python.exe" -m pip install --prefer-binary --no-cache-dir --upgrade miniaudio || exit /b 1
REM --- Qt/graph/MPV bindings ---
if exist ".venv\Scripts\python.exe" call ".venv\Scripts\python.exe" -m pip install --prefer-binary "PyQt5==5.15.*" || exit /b 1
if exist ".venv\Scripts\python.exe" call ".venv\Scripts\python.exe" -m pip install --prefer-binary "pyqtgraph>=0.13,<1.0" || exit /b 1
if exist ".venv\Scripts\python.exe" call ".venv\Scripts\python.exe" -m pip install --prefer-binary "python-mpv>=1.0.6" || exit /b 1
if exist ".venv\Scripts\python.exe" call ".venv\Scripts\python.exe" -m pip install --prefer-binary "PyQtWebEngine==5.15.*" || exit /b 1

rem ignore failures
exit /b 0

:install_psutil
if exist ".venv\Scripts\python.exe" call ".venv\Scripts\python.exe" -m pip install --no-cache-dir --upgrade "psutil>=5.9"
rem ignore failures
exit /b 0
:install_mutagen
if exist ".venv\Scripts\python.exe" call ".venv\Scripts\python.exe" -m pip install --no-cache-dir --upgrade mutagen
rem ignore failures
echo installing some extra packages

exit /b 0

:ensure_core_tools
>>"%FV_INSTALL_LOG%" echo [%DATE% %TIME%] ensure_core_tools
rem Ensures FrameVision command-line tools exist in presets\bin.
set "FV_BIN=%ROOT%presets\bin"
if not exist "%FV_BIN%" mkdir "%FV_BIN%" >nul 2>nul

echo(
echo %TITLE% Tool check: presets\bin %RST%

call :download_sd_cli

set "FV_FFMPEG_MISSING="
for %%F in (ffmpeg.exe ffprobe.exe ffplay.exe) do if not exist "%FV_BIN%\%%F" set "FV_FFMPEG_MISSING=1"
if defined FV_FFMPEG_MISSING (
  echo( FFmpeg bundle: MISSING - downloading latest BtbN Windows GPL build...
  call :download_ffmpeg_bundle
) else (
  echo( FFmpeg bundle: OK
)

for %%F in (ffmpeg.exe ffprobe.exe ffplay.exe) do (
  if exist "%FV_BIN%\%%F" (echo( %%F: OK) else echo( %%F: MISSING)
)
exit /b 0

:download_sd_cli
>>"%FV_INSTALL_LOG%" echo [%DATE% %TIME%] download_sd_cli
if exist "%ROOT%.venv\Scripts\python.exe" (
  "%ROOT%.venv\Scripts\python.exe" -B "%ROOT%runtime\sdcli_tools.py" --root "%ROOT%."
) else if defined PYTHON (
  %PYTHON% -B "%ROOT%runtime\sdcli_tools.py" --root "%ROOT%."
) else if defined PY_CMD (
  %PY_CMD% -B "%ROOT%runtime\sdcli_tools.py" --root "%ROOT%."
) else (
  echo %NOTE%[WARN] Python must be available to install shared sd-cli.%RST%
  exit /b 1
)
if errorlevel 1 (
  echo %NOTE%[WARN] Shared sd-cli update failed; existing binaries were retained.%RST%
  exit /b 1
)
exit /b 0

:download_ffmpeg_bundle
>>"%FV_INSTALL_LOG%" echo [%DATE% %TIME%] download_ffmpeg_bundle
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $bin=(Resolve-Path 'presets\bin').Path; $tmp=Join-Path $env:TEMP ('fv_ffmpeg_' + [guid]::NewGuid().ToString('N')); New-Item -ItemType Directory -Force -Path $tmp | Out-Null; try { [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; $url='https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip'; $zip=Join-Path $tmp 'ffmpeg-master-latest-win64-gpl.zip'; Write-Host 'Downloading ffmpeg-master-latest-win64-gpl.zip'; . (Join-Path $env:FV_INSTALL_ROOT 'presets\extra_env\installer_download.ps1'); Get-FVInstallerFile $url $zip $env:FV_INSTALL_ROOT; Expand-Archive -LiteralPath $zip -DestinationPath $tmp -Force; $ffmpeg=Get-ChildItem -LiteralPath $tmp -Recurse -File -Filter 'ffmpeg.exe' | Select-Object -First 1; if(-not $ffmpeg){ throw 'ffmpeg.exe was not found inside the downloaded archive.' }; $src=$ffmpeg.DirectoryName; foreach($name in @('ffmpeg.exe','ffprobe.exe','ffplay.exe')){ $f=Join-Path $src $name; if(Test-Path $f){ Copy-Item -LiteralPath $f -Destination (Join-Path $bin $name) -Force } }; } finally { Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue }"
if errorlevel 1 echo %NOTE%[WARN] FFmpeg download/extract failed. If this keeps failing, provide a preferred FFmpeg bundle URL.%RST%
exit /b 0

:check
>>"%FV_INSTALL_LOG%" echo [%DATE% %TIME%] check
REM === [AUTO PATCH] Ensure Python is installed before venv creation (Option 1) ===
call :ensure_python
call :ensure_git
if errorlevel 1 echo %NOTE%[WARN] Git could not be installed automatically. Please install Git for Windows manually.%RST%
call :ensure_conda
if errorlevel 1 echo %NOTE%[WARN] Conda could not be installed automatically. Optional Conda-based model installers may not work.%RST%
REM Prefer the interpreter chosen by :ensure_python
if defined PYTHON (
  set "PY_CMD=%PYTHON%"
) else (
  REM Fallback detection (should not happen if ensure_python succeeded)
  for %%V in (3.12 3.11 3.10) do if not defined PY_CMD (
    py -%%V -V >nul 2>nul && set "PY_CMD=py -%%V"
  )
  if not defined PY_CMD (
    for /f "delims=" %%P in ('where python 2^>nul') do (
      echo %%P | find /I "\WindowsApps\python.exe" >nul
      if errorlevel 1 set "PY_CMD=python"
    )
  )
)
REM === [AUTO PATCH END] ===

setlocal EnableExtensions EnableDelayedExpansion

echo(
echo %TITLE% ===============================%RST%
echo(  Requirements and Disk Report
echo %TITLE% ===============================%RST%
echo(

call :ensure_core_tools
echo(

rem --- Python ---
set "PY_CMD="
for %%V in (3.11 3.10) do if not defined PY_CMD (
  py -%%V -V >nul 2>nul && set "PY_CMD=py -%%V"
)
if not defined PY_CMD (
  where python >nul 2>nul && set "PY_CMD=python"
)
if defined PY_CMD (
  for /f "tokens=2 delims= " %%P in ('%PY_CMD% -V 2^>nul') do set "PY_VER=%%P"
  echo( Python: OK ^(!PY_VER!^)
) else (
  echo( Python: NOT FOUND  ^(please install Python 3.10 or 3.11^)
)

echo(

rem --- Virtual environment (.venv) ---
if exist ".venv\Scripts\python.exe" (
  echo( .venv: OK  ^(present^)
  call ".venv\Scripts\activate.bat" >nul 2>nul

REM --- Auto-heal pip junk: remove dash-prefixed broken dists that cause 'Ignoring invalid distribution' warnings
set "_FV_VENV=%CD%\.venv"
set "_FV_SITEPKG=%_FV_VENV%\Lib\site-packages"
if exist "%_FV_SITEPKG%" (
  for /d %%D in ("%_FV_SITEPKG%\-*") do rmdir /s /q "%%~fD" 2>nul
  del /q "%_FV_SITEPKG%\-*.pth" 2>nul
  for /d %%I in ("%_FV_SITEPKG%\-*.dist-info") do rmdir /s /q "%%~fI" 2>nul
)

) else (
  echo( .venv: NOT PRESENT
  choice /C YN /N /M "Create .venv now? [Y/N]: "
  if errorlevel 2 (
    echo( Skipping venv creation.
  ) else (
    if defined PY_CMD (
      %PY_CMD% -m venv .venv
      if errorlevel 1 (
        echo( .venv: CREATE FAILED
      ) else (
        call ".venv\Scripts\activate.bat" >nul 2>nul
        echo( .venv: OK  ^(created^)
      )
    ) else (
      echo( .venv: CANNOT CREATE ^(Python not available^)
    )
  )
)

echo(
rem --- Conda / Miniconda ---
call :_detect_conda
if defined CONDA_BAT (
  echo( Conda: OK ^(!CONDA_BAT!^)
) else if defined CONDA_EXE (
  echo( Conda: OK ^(!CONDA_EXE!^)
) else (
  echo( Conda: NOT FOUND  ^(optional AI model installers may need Miniconda^)
)

echo %GREENB%  Loading system info, This can take a minute %WHITE% 

rem --- Single dxdiag pass for OS/BIOS/CPU/RAM + GPU details ---
set "DXTXT=%TEMP%\dxdiag_framevision.txt"
dxdiag /whql:off /t "%DXTXT%" >nul 2>nul

rem -- OS / BIOS / CPU / RAM --
for /f "usebackq delims=" %%L in (`findstr /C:"Operating System:" /C:"BIOS:" /C:"Processor:" /C:"Memory:" /C:"Available OS Memory:" "%DXTXT%"`) do echo( %%L

echo(
rem -- Tab statuses --
for /f "usebackq delims=" %%L in (`findstr /C:"Display Tab 1:" /C:"Sound Tab 1:" /C:"Input Tab:" "%DXTXT%"`) do echo( %%L

echo(
rem -- GPU block (grouped) --
set "GPU_NAME="
for /f "tokens=1* delims=:" %%A in ('findstr /C:"Card name:" "%DXTXT%"') do if not defined GPU_NAME set "GPU_NAME=%%B"
if defined GPU_NAME (set "GPU_NAME=!GPU_NAME:~1!")
echo( !GPU_NAME!
for /f "usebackq delims=" %%L in (`findstr /R /C:"^ *Manufacturer:" /C:"^ *Chip type:" /C:"^ *DAC type:" /C:"^ *Dedicated Memory:" /C:"^ *Shared Memory:" /C:"^ *Current Mode:" /C:"^ *HDR Support:" "%DXTXT%"`) do echo( %%L

rem VRAM (GiB) from Dedicated Memory
set "VRAM_GB="
for /f "usebackq delims=" %%V in (`powershell -NoProfile -Command "$d=Get-Content -Raw '%DXTXT%' -ErrorAction SilentlyContinue; $m=[regex]::Match($d,'Dedicated Memory:\s*(\d+)\s*MB','IgnoreCase'); if($m.Success){ [math]::Round([double]$m.Groups[1].Value/1024,0).ToString([Globalization.CultureInfo]::InvariantCulture) }"`) do set "VRAM_GB=%%V"
if defined VRAM_GB echo( VRAM: !VRAM_GB! GiB

rem CUDA flag based on vendor in GPU_NAME or Manufacturer
set "CUDA_CAPABLE=NO"
echo(!GPU_NAME!| find /I "NVIDIA" >nul && set "CUDA_CAPABLE=YES"
for /f "tokens=1* delims=:" %%A in ('findstr /R /C:"^ *Manufacturer:" "%DXTXT%"') do (
  echo(%%B| find /I "NVIDIA" >nul && set "CUDA_CAPABLE=YES"
)
echo( CUDA-capable: !CUDA_CAPABLE!

echo(
rem --- Disk space ---
for /f "usebackq tokens=*" %%F in (`powershell -NoProfile -Command "[math]::Round(([IO.DriveInfo]'%CD:~0,3%').AvailableFreeSpace/1GB,0).ToString([System.Globalization.CultureInfo]::InvariantCulture)"`) do set "FREE_GB=%%F"
if not defined FREE_GB set "FREE_GB=0"
echo( Free space on drive %CD:~0,3% : !FREE_GB! GiB

echo(
rem --- Estimated required space (edit if needed) ---
set "BASE_REQ_GB=6"
set "MODELS_REQ_GB=15"
for /f "usebackq delims=" %%R in (`powershell -NoProfile -Command "[math]::Round([double](%BASE_REQ_GB% + %MODELS_REQ_GB%),1).ToString([System.Globalization.CultureInfo]::InvariantCulture)"`) do set "REQ_GB=%%R"
if not defined REQ_GB set "REQ_GB=%BASE_REQ_GB%"
echo( Estimated required (optional installs not included): ~!REQ_GB! GiB  ^(Base app+venv ~!BASE_REQ_GB! GiB  + Models/Zips ~!MODELS_REQ_GB! GiB^)


echo(
rem --- Recommendation ---
set "RECO=Core install (option 2)"
if /I "!CUDA_CAPABLE!"=="YES" set "RECO=GPU install (option 3)"
echo( Suggested: !RECO!

echo(
pause
endlocal & set "_SKIPCLS=1" & goto menu



:_CheckNvidia
rem helper: sets CUDA_CAPABLE=YES if %CAP% contains NVIDIA (case-insensitive), avoids 'ECHO is off.'
setlocal EnableDelayedExpansion
set "S=!CAP:NVIDIA=!"
if not "!S!"=="!CAP!" (
  endlocal & set "CUDA_CAPABLE=YES" & exit /b 0
) else (
  endlocal & exit /b 0
)
:py_found

if defined PY_CMD (

  for /f "tokens=2 delims= " %%P in ('%PY_CMD% -V 2^>nul') do set "PY_VER=%%P"

  echo( Python: !PY_CMD!  (version !PY_VER!)

) else (

 echo( Python: NOT FOUND on PATH. Please install Python 3.10 or 3.11.

)

rem --- Virtual environment (.venv) status & optional create/activate ---

if exist ".venv\Scripts\python.exe" (

  echo( .venv: PRESENT

  call ".venv\Scripts\activate.bat" >nul 2>nul

  set "VENV_ACTIVE=1"

) else (

  echo( .venv: MISSING

  if defined PY_CMD (

    choice /C YN /N /M "Create .venv now? [Y/N]: "

    if errorlevel 2 (

      echo( You chose NO. Returning to menu...

      endlocal & pause & goto menu

    )

    echo( Creating virtual environment...

    %PY_CMD% -m venv .venv

    if errorlevel 1 (

      echo( Failed to create virtual environment. You can retry later.

    ) else (

      echo( Venv created.

      call ".venv\Scripts\activate.bat" >nul 2>nul

      set "VENV_ACTIVE=1"

    )

  )

)

rem --- Pip install target (site-packages) ---

if exist ".venv\Scripts\python.exe" (

  set "SITE_PKGS=%CD%\.venv\Lib\site-packages"

  echo( pip target: !SITE_PKGS!

) else (

  echo( pip target: (venv not created yet)

)

echo.

rem --- GPU detection ---

set "CUDA_CAPABLE=NO"

set "GPU_VENDOR=Other"

set "GPU_NAME="

set "GPU_DRV="

set "GPU_VRAM_GB="

set "GPU_VRAM_RAW="


  set "GPU_NAME=%%~A"

  set "GPU_VRAM_RAW=%%~B"

)

if defined GPU_NAME (



  rem Convert e.g. "8192 MiB" -> GiB via PowerShell

  for /f "delims=" %%G in ('powershell -NoProfile -Command "$m=\"%GPU_VRAM_RAW%\"; if($m -match '\d+'){[math]::Round([double]($m -replace '\D','')/1024,1)}"') do set "GPU_VRAM_GB=%%G"

  set "CUDA_CAPABLE=YES"

  set "GPU_VENDOR=NVIDIA"

  echo( GPU: !GPU_VENDOR!  Name: !GPU_NAME!  Driver: !GPU_DRV!  VRAM: !GPU_VRAM_GB! GiB

  echo( %GREEN%  CUDA-capable: !CUDA_CAPABLE!%GRAY% 

) else (

  for /f "tokens=1,2 delims=|" %%I in ('powershell -NoProfile -Command "(Get-CimInstance Win32_VideoController | Select-Object -First 1 Name,AdapterRAM) | % { '{0}|{1}' -f $_.Name, $_.AdapterRAM }"') do (

    set "GPU_NAME=%%~I"

    set "GPU_RAM_BYTES=%%~J"

  )

  if defined GPU_NAME (

    echo( GPU: !GPU_NAME!

    echo( CUDA-capable: NO

    for /f "delims=" %%V in ('powershell -NoProfile -Command "$b=%GPU_RAM_BYTES%; if($b -and $b -gt 0){[math]::Round([double]$b/1GB,1)}"') do set "GPU_VRAM_GB=%%V"

    if defined GPU_VRAM_GB echo( VRAM: !GPU_VRAM_GB! GiB

    for /f "delims=" %%V in ('powershell -NoProfile -Command "$n='%GPU_NAME%'; if($n -match '(?i)nvidia'){ 'Vendor: NVIDIA' } elseif($n -match '(?i)amd|radeon'){ 'Vendor: AMD' } elseif($n -match '(?i)intel'){ 'Vendor: Intel' } else { 'Vendor: Other' }"') do set "GPU_VENDOR_LINE=%%V"

    if defined GPU_VENDOR_LINE echo( !GPU_VENDOR_LINE!

  ) else (

    echo( GPU: Unable to detect.

    echo( CUDA-capable: NO

  )

)

echo.

rem --- Disk space on install drive ---

for /f "delims=" %%F in ('powershell -NoProfile -Command "$drive=(Get-Location).Path.Substring(0,1); [int]((Get-PSDrive -Name $drive).Free/1GB)"') do set "FREE_GB=%%F"

if not defined FREE_GB set "FREE_GB=0"

echo( Free space on drive %CD:~0,3% : !FREE_GB! GiB

rem --- Estimate required space ---

set "BASE_REQ_GB=5"

set "MODELS_BYTES=0"

set "ZIP_BYTES=0"

if exist "models" (

  for /f "delims=" %%M in ('powershell -NoProfile -Command "if(Test-Path 'models'){ (Get-ChildItem -LiteralPath 'models' -Recurse -Force -File | Measure-Object -Sum Length).Sum }"') do set "MODELS_BYTES=%%M"

)

for /f "delims=" %%Z in ('powershell -NoProfile -Command "(Get-ChildItem -Path . -Filter *.zip -File -Force | Measure-Object -Sum Length).Sum"') do set "ZIP_BYTES=%%Z"

if not defined MODELS_BYTES set "MODELS_BYTES=0"

if not defined ZIP_BYTES set "ZIP_BYTES=0"

for /f "delims=" %%G in ('powershell -NoProfile -Command "$m=[double](%MODELS_BYTES% + %ZIP_BYTES%); [math]::Round($m/1GB,1)"') do set "PRESENT_MODELS_GB=%%G"

if not defined PRESENT_MODELS_GB set "PRESENT_MODELS_GB=0"

if "%PRESENT_MODELS_GB%"=="0" (

  set "EST_MODELS_GB=10"

) else (

  set "EST_MODELS_GB=%PRESENT_MODELS_GB%"

)

for /f "delims=" %%R in ('powershell -NoProfile -Command "[math]::Round([double](%BASE_REQ_GB% + %EST_MODELS_GB%),1)"') do set "REQ_GB=%%R"

if not defined REQ_GB set "REQ_GB=%BASE_REQ_GB%"

echo( Estimated required: ~!REQ_GB! GiB  (Base app+venv ~!BASE_REQ_GB! GiB  + Models/Zips ~!EST_MODELS_GB! GiB)

rem Warning if not enough

set "NEED_WARN="

for /f "delims=" %%C in ('powershell -NoProfile -Command "if([double]%FREE_GB% -lt [double]%REQ_GB%){'WARN'}"') do set "NEED_WARN=%%C"

if defined NEED_WARN (

  powershell -NoProfile -Command "Write-Host 'WARNING: Free space (!FREE_GB! GiB) is less than estimated required (!REQ_GB! GiB).' -ForegroundColor Yellow" 2>nul

  echo( WARNING: Free space (!FREE_GB! GiB) is less than estimated required (!REQ_GB! GiB).

)

echo.

rem --- Recommendation ---

set "RECO=Core install (option 2)"

for /f "delims=" %%K in ('powershell -NoProfile -Command "$v='%GPU_VRAM_GB%'; if($v -and [double]$v -ge 4){'OK'}"') do set "VRAM_OK=%%K"

if /I "%CUDA_CAPABLE%"=="YES" if "%VRAM_OK%"=="OK" set "RECO=GPU install (option 3)"

echo( Suggested: !RECO!

echo.

pause

endlocal & goto menu

:py_found

if defined PY_CMD (

  for /f "delims=" %%P in ('%PY_CMD% -c "import sys; print(\"%s.%s.%s\"% (sys.version_info[0],sys.version_info[1],sys.version_info[2]))"') do set "PY_VER=%%P"

  echo Python: !PY_CMD!  (version !PY_VER!)

) else (

  echo Python: NOT FOUND on PATH. Please install Python 3.10 or 3.11.

)

rem --- Virtual environment (.venv) status & optional create/activate ---

if exist ".venv\Scripts\python.exe" (

  echo .venv: PRESENT

  call ".venv\Scripts\activate.bat" >nul 2>nul

  set "VENV_ACTIVE=1"

) else (

  echo .venv: MISSING

  if defined PY_CMD (

    choice /C YN /N /M "Create .venv now? [Y/N]: "

    if errorlevel 2 (

      echo You chose NO. Returning to menu...

      endlocal & pause & goto menu

    )

    echo Creating virtual environment...

    %PY_CMD% -m venv .venv

    if errorlevel 1 (

      echo Failed to create virtual environment. You can retry later.

    ) else (

      echo Venv created.

      call ".venv\Scripts\activate.bat" >nul 2>nul

      set "VENV_ACTIVE=1"

    )

  )

)

rem --- Pip install target (site-packages) ---

if exist ".venv\Scripts\python.exe" (

  for /f "delims=" %%S in ('".\.venv\Scripts\python.exe" -c "import sysconfig;print(sysconfig.get_paths().get(\"purelib\",\"\"))"') do set "SITE_PKGS=%%S"

  echo pip target: !SITE_PKGS!

) else (

  echo pip target: (venv not created yet)

)

echo.

rem --- GPU detection ---

set "CUDA_CAPABLE=NO"

set "GPU_VENDOR=Other"

set "GPU_NAME="

set "GPU_DRV="

set "GPU_VRAM_GB="

set "GPU_VRAM_RAW="


  set "GPU_NAME=%%~A"

  set "GPU_VRAM_RAW=%%~B"

)

if defined GPU_NAME (



  rem Convert e.g. "8192 MiB" -> GiB via PowerShell

  for /f "delims=" %%G in ('powershell -NoProfile -Command "$m=\"%GPU_VRAM_RAW%\"; if($m -match '\d+'){[math]::Round([double]($m -replace '\D','')/1024,1)}"') do set "GPU_VRAM_GB=%%G"

  set "CUDA_CAPABLE=YES"

  set "GPU_VENDOR=NVIDIA"

  echo GPU: !GPU_VENDOR!  Name: !GPU_NAME!  Driver: !GPU_DRV!  VRAM: !GPU_VRAM_GB! GiB

  echo CUDA-capable: !CUDA_CAPABLE!

) else (

  for /f "tokens=1,2 delims=|" %%I in ('powershell -NoProfile -Command "(Get-CimInstance Win32_VideoController | Select-Object -First 1 Name,AdapterRAM) | % { '{0}|{1}' -f $_.Name, $_.AdapterRAM }"') do (

    set "GPU_NAME=%%~I"

    set "GPU_RAM_BYTES=%%~J"

  )

  if defined GPU_NAME (

    echo GPU: !GPU_NAME!

    echo CUDA-capable: NO

    for /f "delims=" %%V in ('powershell -NoProfile -Command "$b=%GPU_RAM_BYTES%; if($b -and $b -gt 0){[math]::Round([double]$b/1GB,1)}"') do set "GPU_VRAM_GB=%%V"

    if defined GPU_VRAM_GB echo VRAM: !GPU_VRAM_GB! GiB

    for /f "delims=" %%V in ('powershell -NoProfile -Command "$n='%GPU_NAME%'; if($n -match '(?i)nvidia'){ 'Vendor: NVIDIA' } elseif($n -match '(?i)amd|radeon'){ 'Vendor: AMD' } elseif($n -match '(?i)intel'){ 'Vendor: Intel' } else { 'Vendor: Other' }"') do set "GPU_VENDOR_LINE=%%V"

    if defined GPU_VENDOR_LINE echo !GPU_VENDOR_LINE!

  ) else (

    echo GPU: Unable to detect.

    echo CUDA-capable: NO

  )

)

echo.

rem --- Disk space on install drive ---

for /f "delims=" %%F in ('powershell -NoProfile -Command "$drive=(Get-Location).Path.Substring(0,1); [int]((Get-PSDrive -Name $drive).Free/1GB)"') do set "FREE_GB=%%F"

if not defined FREE_GB set "FREE_GB=0"

echo Free space on drive %CD:~0,3% : !FREE_GB! GiB

rem --- Estimate required space ---

set "BASE_REQ_GB=5"

set "MODELS_BYTES=0"

set "ZIP_BYTES=0"

if exist "models" (

  for /f "delims=" %%M in ('powershell -NoProfile -Command "if(Test-Path 'models'){ (Get-ChildItem -LiteralPath 'models' -Recurse -Force -File | Measure-Object -Sum Length).Sum }"') do set "MODELS_BYTES=%%M"

)

for /f "delims=" %%Z in ('powershell -NoProfile -Command "(Get-ChildItem -Path . -Filter *.zip -File -Force | Measure-Object -Sum Length).Sum"') do set "ZIP_BYTES=%%Z"

if not defined MODELS_BYTES set "MODELS_BYTES=0"

if not defined ZIP_BYTES set "ZIP_BYTES=0"

for /f "delims=" %%G in ('powershell -NoProfile -Command "$m=[double](%MODELS_BYTES% + %ZIP_BYTES%); [math]::Round($m/1GB,1)"') do set "PRESENT_MODELS_GB=%%G"

if not defined PRESENT_MODELS_GB set "PRESENT_MODELS_GB=0"

if "%PRESENT_MODELS_GB%"=="0" (

  set "EST_MODELS_GB=10"

) else (

  set "EST_MODELS_GB=%PRESENT_MODELS_GB%"

)

for /f "delims=" %%R in ('powershell -NoProfile -Command "[math]::Round([double](%BASE_REQ_GB% + %EST_MODELS_GB%),1)"') do set "REQ_GB=%%R"

if not defined REQ_GB set "REQ_GB=%BASE_REQ_GB%"

echo Estimated required: ~!REQ_GB! GiB  ^(Base app+venv ~!BASE_REQ_GB! GiB  + Models/Zips ~!EST_MODELS_GB! GiB^)

rem Warning if not enough

set "NEED_WARN="

for /f "delims=" %%C in ('powershell -NoProfile -Command "if([double]%FREE_GB% -lt [double]%REQ_GB%){'WARN'}"') do set "NEED_WARN=%%C"

if defined NEED_WARN (

  powershell -NoProfile -Command "Write-Host 'WARNING: Free space (!FREE_GB! GiB) is less than estimated required (!REQ_GB! GiB).' -ForegroundColor Yellow" 2>nul

  echo WARNING: Free space (!FREE_GB! GiB) is less than estimated required (!REQ_GB! GiB).

)

echo.

rem --- Recommendation ---

set "RECO=Core install (option 2)"

for /f "delims=" %%K in ('powershell -NoProfile -Command "$v='%GPU_VRAM_GB%'; if($v -and [double]$v -ge 4){'OK'}"') do set "VRAM_OK=%%K"

if /I "%CUDA_CAPABLE%"=="YES" if "%VRAM_OK%"=="OK" set "RECO=GPU install (option 3)"

echo Suggested: !RECO!

echo.

pause

endlocal & goto menu

:py_found

if defined PY_CMD (

  for /f "usebackq delims=" %%P in (`%PY_CMD% -c "import sys; print('.'.join(map(str,sys.version_info[:3])))"`) do set "PY_VER=%%P"

  echo Python: !PY_CMD!  ^(version !PY_VER!^)

) else (

  echo Python: NOT FOUND on PATH. Please install Python 3.10 or 3.11.

)

rem --- Virtual environment (.venv) status & optional create/activate ---

if exist ".venv\Scripts\python.exe" (

  echo .venv: PRESENT

  call ".venv\Scripts\activate.bat" >nul 2>nul

  set "VENV_ACTIVE=1"

) else (

  echo .venv: MISSING

  if defined PY_CMD (

    choice /C YN /N /M "Create .venv now? [Y/N]: "

    if errorlevel 2 (

      echo You chose NO. Returning to menu...

      endlocal & pause & goto menu

    )

    echo Creating virtual environment...

    %PY_CMD% -m venv .venv

    if errorlevel 1 (

      echo Failed to create virtual environment. You can retry later.

    ) else (

      echo Venv created.

      call ".venv\Scripts\activate.bat" >nul 2>nul

      set "VENV_ACTIVE=1"

    )

  )

)

rem --- Pip install target (site-packages) ---

if exist ".venv\Scripts\python.exe" (

  for /f "usebackq delims=" %%S in (`".\.venv\Scripts\python.exe" -c "import sysconfig;print(sysconfig.get_paths()['purelib'])"`) do set "SITE_PKGS=%%S"

  echo pip target: !SITE_PKGS!

) else (

  echo pip target: (venv not created yet)

)

echo.

rem --- GPU detection ---

set "CUDA_CAPABLE=NO"

set "GPU_VENDOR=Other"

set "GPU_NAME="

set "GPU_DRV="

set "GPU_VRAM_GB="


  set "GPU_NAME=%%~A"

  set "GPU_DRV=%%~B"

  set "GPU_VRAM_RAW=%%~C"

)

if defined GPU_NAME (

  rem Convert e.g. "8192 MiB" -> GiB via PowerShell

  for /f "usebackq delims=" %%G in (`powershell -NoProfile -Command "$m='%GPU_VRAM_RAW%'; if($m -match '\\d+'){[math]::Round([double]($m -replace '\\D','')/1024,1)}"`) do set "GPU_VRAM_GB=%%G"

  set "CUDA_CAPABLE=YES"

  set "GPU_VENDOR=NVIDIA"

  echo GPU: !GPU_VENDOR!  Name: !GPU_NAME!  Driver: !GPU_DRV!  VRAM: !GPU_VRAM_GB! GiB

  echo CUDA-capable: !CUDA_CAPABLE!

) else (

  for /f "usebackq tokens=1,2 delims=|" %%I in (`powershell -NoProfile -Command "(Get-CimInstance Win32_VideoController | Select-Object -First 1 Name,AdapterRAM) | %%{ '{0}|{1}' -f $_.Name, $_.AdapterRAM }"`) do (

    set "GPU_NAME=%%~I"

    set "GPU_RAM_BYTES=%%~J"

  )

  if defined GPU_NAME (

    echo GPU: !GPU_NAME!

    echo CUDA-capable: NO

    for /f "usebackq delims=" %%V in (`powershell -NoProfile -Command "$b=%GPU_RAM_BYTES%; if($b -and $b -gt 0){[math]::Round([double]$b/1GB,1)}"` ) do set "GPU_VRAM_GB=%%V"

    if defined GPU_VRAM_GB echo VRAM: !GPU_VRAM_GB! GiB

    echo.

    for /f "usebackq delims=" %%V in (`powershell -NoProfile -Command "$n='%GPU_NAME%'; if($n -match '(?i)nvidia'){ 'Vendor: NVIDIA' } elseif($n -match '(?i)amd|radeon'){ 'Vendor: AMD' } elseif($n -match '(?i)intel'){ 'Vendor: Intel' } else { 'Vendor: Other' }"`) do set "GPU_VENDOR_LINE=%%V"

    if defined GPU_VENDOR_LINE echo !GPU_VENDOR_LINE!

  ) else (

    echo GPU: Unable to detect.

    echo CUDA-capable: NO

  )

)

echo.

rem --- Disk space on install drive ---

for /f "usebackq tokens=*" %%F in (`powershell -NoProfile -Command "[int]([System.IO.DriveInfo]::GetDrives() ^| ?{\$_.Name -eq (Get-Location).Path.Substring(0,3)}).AvailableFreeSpace/1GB"` ) do set "FREE_GB=%%F"

echo Free space on drive %CD:~0,3% : !FREE_GB! GiB

rem --- Estimate required space ---

set "BASE_REQ_GB=5"

set "MODELS_BYTES=0"

if exist "models" (

  for /f "usebackq delims=" %%M in (`powershell -NoProfile -Command "if(Test-Path 'models'){ (Get-ChildItem -LiteralPath 'models' -Recurse -Force -File ^| Measure-Object -Sum Length).Sum }"` ) do set "MODELS_BYTES=%%M"

)

rem Also include top-level ZIP packs (if any)

for /f "usebackq delims=" %%Z in (`powershell -NoProfile -Command "(Get-ChildItem -Path . -Filter *.zip -File -Force | Measure-Object -Sum Length).Sum"` ) do set "ZIP_BYTES=%%Z"

if not defined ZIP_BYTES set "ZIP_BYTES=0"

for /f "usebackq delims=" %%G in (`powershell -NoProfile -Command "$m=[double](%MODELS_BYTES% + %ZIP_BYTES%); [math]::Round($m/1GB,1)"`) do set "PRESENT_MODELS_GB=%%G"

set "EST_MODELS_GB="

if "%PRESENT_MODELS_GB%"=="0" (

  set "EST_MODELS_GB=10"

) else (

  set "EST_MODELS_GB=%PRESENT_MODELS_GB%"

)

for /f "usebackq delims=" %%R in (`powershell -NoProfile -Command "[math]::Round([double](%BASE_REQ_GB% + %EST_MODELS_GB%),1)"`) do set "REQ_GB=%%R"

echo Estimated required: ~!REQ_GB! GiB  ^(Base app+venv ~!BASE_REQ_GB! GiB  + Models/Zips ~!EST_MODELS_GB! GiB^)

rem Warning if not enough

set "NEED_WARN="

for /f "usebackq delims=" %%C in (`powershell -NoProfile -Command "if([double]%FREE_GB% -lt [double]%REQ_GB%){'WARN'}"` ) do set "NEED_WARN=%%C"

if defined NEED_WARN (

  powershell -NoProfile -Command "Write-Host 'WARNING: Free space (!FREE_GB! GiB) is less than estimated required (!REQ_GB! GiB).' -ForegroundColor Yellow" 2>nul

  echo WARNING: Free space (!FREE_GB! GiB) is less than estimated required (!REQ_GB! GiB).

)

echo.

rem --- Recommendation ---

set "RECO=Core install (option 2)"

for /f "usebackq delims=" %%K in (`powershell -NoProfile -Command "$v='%GPU_VRAM_GB%'; if($v -and [double]$v -ge 4){'OK'}"` ) do set "VRAM_OK=%%K"

if /I "%CUDA_CAPABLE%"=="YES" if "%VRAM_OK%"=="OK" set "RECO=GPU install (option 3)"

echo Suggested: !RECO!

echo.

pause

endlocal & goto menu

:extras_only
rem Run only optional extras (WAN 2.2, Z-image, Ace Music, GFPGAN, Hunyuan Video 1.5, SDXL Juggernaut) without core/CUDA reinstall
call :ensure_python || exit /b 1
call :ensure_venv   || exit /b 1
call :select_extras
rem --- Run selected extras only ---
if "%WAN22_EXTRA%"=="1" (
  if exist "%ROOT%presets\extra_env\wan22_setup.bat" (
    call "%ROOT%presets\extra_env\wan22_setup.bat"
  ) else (
    echo %NOTE%[WARN] WAN 2.2 extra selected, but "%ROOT%presets\extra_env\wan22_setup.bat" was not found.%RST%
  )
)
if "%COMFUI_EXTRA%"=="1" (
  if exist "%ROOT%presets\extra_env\zimage_install.bat" (
    call "%ROOT%presets\extra_env\zimage_install.bat"
  ) else (
    echo %NOTE%[WARN] Z-image selected, but "%ROOT%presets\extra_env\zimage_install.bat" was not found.%RST%
  )
)
if "%ACE_EXTRA%"=="1" (
  if exist "%ROOT%presets\extra_env\ace_setup.bat" (
    call "%ROOT%presets\extra_env\ace_setup.bat"
  ) else (
    echo %NOTE%[WARN] Ace Music selected, but "%ROOT%presets\extra_env\ace_setup.bat" was not found.%RST%
  )
)

if "%GFPGAN_EXTRA%"=="1" (
  if exist "%ROOT%presets\extra_env\gfpgan_install.bat" (
    call "%ROOT%presets\extra_env\gfpgan_install.bat"
  ) else (
    echo %NOTE%[WARN] GFPGAN selected, but "%ROOT%presets\extra_env\gfpgan_install.bat" was not found.%RST%
  )
)
if "%HUNYUAN15_EXTRA%"=="1" (
  if exist "%ROOT%presets\extra_env\hunuyan15_install.bat" (
    call "%ROOT%presets\extra_env\hunuyan15_install.bat"
  ) else (
    echo %NOTE%[WARN] Hunyuan Video 1.5 selected, but "%ROOT%presets\extra_env\hunuyan15_install.bat" was not found.%RST%
  )
)
if "%SDXLJUGG_EXTRA%"=="1" (
  if exist "%ROOT%scripts\download_sd_models.py" (
    echo %NOTE%Installing SDXL Juggernaut XL v9 model...%RST%
    pushd "%ROOT%scripts"
    call ".venv\Scripts\python.exe" -u download_sd_models.py
    popd
  ) else (
    echo %NOTE%[WARN] SDXL Juggernaut extra selected, but "%ROOT%scripts\download_sd_models.py" was not found.%RST%
  )
)
echo.
echo Optional installs completed.
pause
goto menu

:select_extras
rem Second-page menu for optional extra installs (WAN 2.2, Z-image, Ace Music, GFPGAN, Hunyuan Video 1.5, SDXL Juggernaut)
set "WAN22_EXTRA=0"
set "COMFUI_EXTRA=0"
set "ACE_EXTRA=0"
set "GFPGAN_EXTRA=0"
set "HUNYUAN15_EXTRA=0"
set "SDXLJUGG_EXTRA=0"
:extras_menu
cls
echo.
echo %TITLE%==============================================%RST%
echo %BOLD%      Extra options for this install%RST%
echo %TITLE%==============================================%RST%
echo.
echo %NOTE% Type 1,2,3,.. to enable/disable optional installs.%RST%
echo.
echo %ITEM% 1^)  WAN 2.2 text/image/ video to Video%RST%
echo %NOTE%      Needs about 30 gigabyte of extra space on disk.%RST%
if "%WAN22_EXTRA%"=="1" (
  echo %GREEN%      [X] Enabled%RST%
) else (
  echo %RED%      [ ] Disabled%RST%
)
echo %ITEM% 2^)  Z-image Turbo %RST%
echo %NOTE%      needs 30-35 gig extra space on disk%RST%
echo %NOTE%      12-16 gigabyte VRAM recommended.%RST%
if "%COMFUI_EXTRA%"=="1" (
  echo %GREEN%      [X] Enabled%RST%
) else (
  echo %RED%      [ ] Disabled%RST%
)
echo %ITEM% 3^)  Ace step Music%RST%
echo %NOTE%      Takes about ~6 GiB of additional disk space.%RST%
if "%ACE_EXTRA%"=="1" (
  echo %GREEN%      [X] Enabled%RST%
) else (
  echo %RED%      [ ] Disabled%RST%
)
echo %ITEM% 4^)  GFPGAN Face restorer/enhancer%RST%
echo %NOTE%      Less than 400 MB download.%RST%
echo %NOTE%      Environment needs 5 GiB to run this model.%RST%
if "%GFPGAN_EXTRA%"=="1" (
  echo %GREEN%      [X] Enabled%RST%
) else (
  echo %RED%      [ ] Disabled%RST%
)
echo %ITEM% 5^)  Hunyuan Video 1.5%RST%
echo %NOTE%      16 gigabyte Vram recommended for 480p.%RST%
echo %NOTE%      8 variants, 35-50 gigabyte per model.%RST%
echo %NOTE%      Installer downloads distilled 480p model (35 gig).%RST%%
if "%HUNYUAN15_EXTRA%"=="1" (
  echo %GREEN%      [X] Enabled%RST%
) else (
  echo %RED%      [ ] Disabled%RST%
)
echo %ITEM% 6^)  SDXL Juggernaut XL v9 Text to image model%RST%
echo %NOTE%      needs about 6.5 gigabyte.%RST%
echo %NOTE%      For low vram users (6-12 gig vram).%RST%
if "%SDXLJUGG_EXTRA%"=="1" (
  echo %GREEN%      [X] Enabled%RST%
) else (
  echo %RED%      [ ] Disabled%RST%
)
echo %ITEM% 7^)  Start install with current selections%RST%
echo %ITEM% 8^)  Back to main menu%RST%
echo.
choice /C 12345678 /N /M "Choose: "%RST%
set "ECHOICE=%ERRORLEVEL%"
if "%ECHOICE%"=="1" goto toggle_wan22_extra
if "%ECHOICE%"=="2" goto toggle_comfui_extra
if "%ECHOICE%"=="3" goto toggle_ace_extra
if "%ECHOICE%"=="4" goto toggle_gfpgan_extra
if "%ECHOICE%"=="5" goto toggle_hunyuan15_extra
if "%ECHOICE%"=="6" goto toggle_sdxljugg_extra
if "%ECHOICE%"=="7" goto extras_done
if "%ECHOICE%"=="8" goto menu
goto extras_menu

:toggle_wan22_extra
if "%WAN22_EXTRA%"=="0" (
  set "WAN22_EXTRA=1"
) else (
  set "WAN22_EXTRA=0"
)
goto extras_menu

:toggle_comfui_extra
if "%COMFUI_EXTRA%"=="0" (
  set "COMFUI_EXTRA=1"
) else (
  set "COMFUI_EXTRA=0"
)
goto extras_menu

:toggle_ace_extra
if "%ACE_EXTRA%"=="0" (
  set "ACE_EXTRA=1"
) else (
  set "ACE_EXTRA=0"
)
goto extras_menu



:toggle_gfpgan_extra
if "%GFPGAN_EXTRA%"=="0" (
  set "GFPGAN_EXTRA=1"
) else (
  set "GFPGAN_EXTRA=0"
)
goto extras_menu

:toggle_hunyuan15_extra
if "%HUNYUAN15_EXTRA%"=="0" (
  set "HUNYUAN15_EXTRA=1"
) else (
  set "HUNYUAN15_EXTRA=0"
)
goto extras_menu

:toggle_sdxljugg_extra
if "%SDXLJUGG_EXTRA%"=="0" (
  set "SDXLJUGG_EXTRA=1"
) else (
  set "SDXLJUGG_EXTRA=0"
)
goto extras_menu

:extras_done
rem Return to caller (core/cuda/extras_only) with WAN22_EXTRA / COMFUI_EXTRA / ACE_EXTRA / GFPGAN_EXTRA / HUNYUAN15_EXTRA / SDXLJUGG_EXTRA set
exit /b 0

:core
>>"%FV_INSTALL_LOG%" echo [%DATE% %TIME%] core
if defined FV_JOB echo FVSTEP 1 7 Checking Python and portable downloader
call :ensure_python || (echo.& echo %BRIGHT_RED%Python setup failed.%RST%& if defined FV_JOB exit /b 1
 pause & goto menu)
if defined FV_JOB echo FVSTEP 2 7 Preparing the application environment
call :ensure_venv   || (echo.& echo %BRIGHT_RED%Venv creation failed.%RST%& if defined FV_JOB exit /b 1
 pause & goto menu)
if defined FV_JOB echo FVSTEP 3 7 Checking Git
call :ensure_git   || (echo.& echo %BRIGHT_RED%Git setup failed.%RST%& if defined FV_JOB exit /b 1
 pause & goto menu)
rem Optional installs were moved inside the FrameVision app. (Installer extras disabled.)
set "WAN22_EXTRA=0"
set "COMFUI_EXTRA=0"
set "ACE_EXTRA=0"
set "GFPGAN_EXTRA=0"
set "HUNYUAN15_EXTRA=0"
set "SDXLJUGG_EXTRA=0"

rem --- Run selected extras for this Core install (if any) ---
if "%WAN22_EXTRA%"=="1" (
  if exist "%ROOT%presets\extra_env\wan22_setup.bat" (
    call "%ROOT%presets\extra_env\wan22_setup.bat"
  ) else (
    echo %NOTE%[WARN] WAN 2.2 extra selected, but "%ROOT%presets\extra_env\wan22_setup.bat" was not found.%RST%
  )
)
if "%COMFUI_EXTRA%"=="1" (
  if exist "%ROOT%presets\extra_env\zimage_install.bat" (
    call "%ROOT%presets\extra_env\zimage_install.bat"
  ) else (
    echo %NOTE%[WARN] Z-image selected, but "%ROOT%presets\extra_env\zimage_install.bat" was not found.%RST%
  )
)
if "%ACE_EXTRA%"=="1" (
  if exist "%ROOT%presets\extra_env\ace_setup.bat" (
    call "%ROOT%presets\extra_env\ace_setup.bat"
  ) else (
    echo %NOTE%[WARN] Ace Music selected, but "%ROOT%presets\extra_env\ace_setup.bat" was not found.%RST%
  )
)

if "%GFPGAN_EXTRA%"=="1" (
  if exist "%ROOT%presets\extra_env\gfpgan_install.bat" (
    call "%ROOT%presets\extra_env\gfpgan_install.bat"
  ) else (
    echo %NOTE%[WARN] GFPGAN selected, but "%ROOT%presets\extra_env\gfpgan_install.bat" was not found.%RST%
  )
)
if "%HUNYUAN15_EXTRA%"=="1" (
  if exist "%ROOT%presets\extra_env\hunuyan15_install.bat" (
    call "%ROOT%presets\extra_env\hunuyan15_install.bat"
  ) else (
    echo %NOTE%[WARN] Hunyuan Video 1.5 selected, but "%ROOT%presets\extra_env\hunuyan15_install.bat" was not found.%RST%
  )
)
if "%SDXLJUGG_EXTRA%"=="1" (
  if exist "%ROOT%scripts\download_sd_models.py" (
    echo %NOTE%Installing SDXL Juggernaut XL v9 model...%RST%
    pushd "%ROOT%scripts"
    call ".venv\Scripts\python.exe" -u download_sd_models.py
    popd
  ) else (
    echo %NOTE%[WARN] SDXL Juggernaut extra selected, but "%ROOT%scripts\download_sd_models.py" was not found.%RST%
  )
)
if defined FV_JOB echo FVSTEP 4 7 Installing shared libraries
call :pip_upgrade || goto pip_fail
echo Installing core requirements...
if defined FV_JOB echo FVSTEP 5 7 Installing FrameVision core
if exist requirements-core.txt (
if exist ".venv\Scripts\python.exe"   call ".venv\Scripts\python.exe" -m pip install --no-cache-dir --upgrade -r requirements-core.txt
  if errorlevel 1 goto pip_fail
)
call :install_psutil
if not exist "bin" mkdir "bin"

rem === Download tools/models for Core repair/reset ===
rem Keep this directly before the app launch so option 2 also restores the default describe model.
if exist "scripts\download_externals.py" (
  if exist ".venv\Scripts\python.exe" (
    echo Running download_externals.py for Core repair/reset...
    if defined FV_JOB echo FVSTEP 6 7 Checking external tools and models
call :logged_externals
    if errorlevel 1 if defined FV_JOB exit /b 1
    if errorlevel 1 echo %BRIGHT_YELLOW%[WARN] download_externals.py had issues; continuing to launch FrameVision.%RST%
  ) else (
    echo %BRIGHT_YELLOW%[WARN] .venv Python was not found, so download_externals.py could not run.%RST%
  )
) else (
  echo %BRIGHT_YELLOW%[WARN] scripts\download_externals.py was not found; skipping external downloads.%RST%
)

if defined FV_JOB echo FVSTEP 7 7 Finishing setup
echo > ".installed_core"
if errorlevel 1 goto pip_fail
>>"%FV_INSTALL_LOG%" echo Core install complete.
echo Core install complete.
if defined FV_JOB exit /b 0
if exist "framevision_run.py" (
  echo Launching FrameVision...
  start "" "start.bat"
  echo.
  echo %GREEN%Install finished. Returning to menu...%RST%
  timeout /t 2 >nul
  goto menu
) else (
  echo framevision_run.py was not found here; returning to menu.
  pause
  goto menu
)

:cpu
call :ensure_python || (echo.& echo %BRIGHT_RED%Python setup failed.%RST%& pause & goto menu)
call :ensure_venv   || (echo.& echo %BRIGHT_RED%Venv creation failed.%RST%& pause & goto menu)
call :ensure_git   || (echo.& echo %BRIGHT_RED%Git setup failed.%RST%& pause & goto menu)
call :pip_upgrade
echo Installing CPU stack...
if exist requirements-core.txt (
if exist ".venv\Scripts\python.exe"   call ".venv\Scripts\python.exe" -m pip install --no-cache-dir --upgrade -r requirements-core.txt
  if errorlevel 1 goto pip_fail
)
if exist ".venv\Scripts\python.exe" call ".venv\Scripts\python.exe" -m pip install --no-cache-dir --force-reinstall torch==2.3.1+cpu --index-url https://download.pytorch.org/whl/cpu
call ".venv\Scripts\python.exe" -m pip install --no-cache-dir --upgrade torchvision==0.18.1+cpu torchaudio==2.3.1+cpu --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto pip_fail
if exist requirements-cpu.txt (
if exist ".venv\Scripts\python.exe"   call ".venv\Scripts\python.exe" -m pip install --no-cache-dir --upgrade -r requirements-cpu.txt
  if errorlevel 1 goto pip_fail
)
rem === Download tools & models for CPU (non-CUDA) ===
if errorlevel 1 echo( (warning) tool download had issues; continuing...
call :logged_externals
IF %ERRORLEVEL% NEQ 0 (
  echo download_externals failed with exit code %ERRORLEVEL%.
  echo Not launching the app. Press any key to continue . . .
  pause >nul
  goto :eof
)

echo === VERSION SUMMARY ===
call ".venv\Scripts\python.exe" -c "import sys;import pkgutil;import importlib;mods=[\'diffusers\',\'transformers\',\'huggingface_hub\',\'torch\'];print(\'Python:\',sys.version.split()[0]);print(\'CUDA torch:\',__import__(\'torch\').version.cuda);print(\'\'.join([m+\' \'+__import__(m).__version__+\'\n\' for m in mods if pkgutil.find_loader(m)]))"
if errorlevel 1 echo( (warning) model download had issues; continuing...

call :install_psutil
call :install_mutagen

echo > ".installed_cpu"
if exist "framevision_run.py" (
  echo CPU install complete. Launching FrameVision...
  start "" "start.bat"
  echo.
  echo %GREEN%Install finished. Returning to menu...%RST%
  timeout /t 2 >nul
  goto menu
) else (
  echo CPU install complete, but framevision_run.py is missing; returning to menu.
  pause
  goto menu
)

:cuda
>>"%FV_INSTALL_LOG%" echo [%DATE% %TIME%] cuda
if defined FV_JOB echo FVSTEP 1 10 Checking Python and portable downloader
call :ensure_python || (echo.& echo %BRIGHT_RED%Python setup failed.%RST%& if defined FV_JOB exit /b 1
 pause & goto menu)
if defined FV_JOB echo FVSTEP 2 10 Preparing the application environment
call :ensure_venv   || (echo.& echo %BRIGHT_RED%Venv creation failed.%RST%& if defined FV_JOB exit /b 1
 pause & goto menu)
if defined FV_JOB echo FVSTEP 3 10 Checking Git
call :ensure_git   || (echo.& echo %BRIGHT_RED%Git setup failed.%RST%& if defined FV_JOB exit /b 1
 pause & goto menu)
rem Optional installs were moved inside the FrameVision app. (Installer extras disabled.)
set "WAN22_EXTRA=0"
set "COMFUI_EXTRA=0"
set "ACE_EXTRA=0"
set "GFPGAN_EXTRA=0"
set "HUNYUAN15_EXTRA=0"
set "SDXLJUGG_EXTRA=0"

rem --- Run selected extras for this CUDA install (if any) ---
if "%WAN22_EXTRA%"=="1" (
  if exist "%ROOT%presets\extra_env\wan22_setup.bat" (
    call "%ROOT%presets\extra_env\wan22_setup.bat"
  ) else (
    echo %NOTE%[WARN] WAN 2.2 extra selected, but "%ROOT%presets\extra_env\wan22_setup.bat" was not found.%RST%
  )
)
if "%COMFUI_EXTRA%"=="1" (
  if exist "%ROOT%presets\extra_env\zimage_install.bat" (
    call "%ROOT%presets\extra_env\zimage_install.bat"
  ) else (
    echo %NOTE%[WARN] Z-image selected, but "%ROOT%presets\extra_env\zimage_install.bat" was not found.%RST%
  )
)
if "%ACE_EXTRA%"=="1" (
  if exist "%ROOT%presets\extra_env\ace_setup.bat" (
    call "%ROOT%presets\extra_env\ace_setup.bat"
  ) else (
    echo %NOTE%[WARN] Ace Music selected, but "%ROOT%presets\extra_env\ace_setup.bat" was not found.%RST%
  )
)

if "%GFPGAN_EXTRA%"=="1" (
  if exist "%ROOT%presets\extra_env\gfpgan_install.bat" (
    call "%ROOT%presets\extra_env\gfpgan_install.bat"
  ) else (
    echo %NOTE%[WARN] GFPGAN selected, but "%ROOT%presets\extra_env\gfpgan_install.bat" was not found.%RST%
  )
)
if "%HUNYUAN15_EXTRA%"=="1" (
  if exist "%ROOT%presets\extra_env\hunuyan15_install.bat" (
    call "%ROOT%presets\extra_env\hunuyan15_install.bat"
  ) else (
    echo %NOTE%[WARN] Hunyuan Video 1.5 selected, but "%ROOT%presets\extra_env\hunuyan15_install.bat" was not found.%RST%
  )
)
if "%SDXLJUGG_EXTRA%"=="1" (
  if exist "%ROOT%scripts\download_sd_models.py" (
    echo %NOTE%Installing SDXL Juggernaut XL v9 model...%RST%
    pushd "%ROOT%scripts"
    call ".venv\Scripts\python.exe" -u download_sd_models.py
    popd
  ) else (
    echo %NOTE%[WARN] SDXL Juggernaut extra selected, but "%ROOT%scripts\download_sd_models.py" was not found.%RST%
  )
)
if defined FV_JOB echo FVSTEP 4 10 Checking sd-cli and FFmpeg
call :ensure_core_tools
for %%F in (sd-cli.exe ffmpeg.exe ffprobe.exe ffplay.exe) do if not exist "presets\bin\%%F" (echo Missing required file: "presets\bin\%%F" & goto pip_fail)
if defined FV_JOB echo FVSTEP 5 10 Installing shared libraries
call :pip_upgrade || goto pip_fail
if exist scripts\external_downloader.py (
  call ".venv\Scripts\python.exe" scripts\external_downloader.py >>"%FV_INSTALL_LOG%" 2>&1
  if errorlevel 1 goto pip_fail
)
if defined FV_JOB echo FVSTEP 6 10 Installing PyTorch and CUDA libraries
echo Installing CUDA stack...
if exist ".venv\Scripts\python.exe" call ".venv\Scripts\python.exe" -m pip install --no-cache-dir --force-reinstall torch==2.3.1+cu121 --index-url https://download.pytorch.org/whl/cu121
if errorlevel 1 goto pip_fail
call ".venv\Scripts\python.exe" -m pip install --no-cache-dir --upgrade torchvision==0.18.1+cu121 torchaudio==2.3.1+cu121 --index-url https://download.pytorch.org/whl/cu121
if errorlevel 1 goto pip_fail
if defined FV_JOB echo FVSTEP 7 10 Installing FrameVision core
if exist requirements-core.txt (
if exist ".venv\Scripts\python.exe"   call ".venv\Scripts\python.exe" -m pip install --no-cache-dir --upgrade -r requirements-core.txt
  if errorlevel 1 goto pip_fail
)
echo Installing Diffusers for TXT->IMG...
if errorlevel 1 goto pip_fail
if defined FV_JOB echo FVSTEP 8 10 Installing AI dependencies
if exist requirements-gpu.txt (
if exist ".venv\Scripts\python.exe"   call ".venv\Scripts\python.exe" -m pip install --no-cache-dir --upgrade "diffusers>=0.30.0"
  if errorlevel 1 goto pip_fail
rem call :maybe_install_qwen_t2i

if exist ".venv\Scripts\python.exe"   call ".venv\Scripts\python.exe" -m pip install --no-cache-dir --upgrade -r requirements-gpu.txt
  if errorlevel 1 goto pip_fail
)
rem === Download tools & models for GPU (CUDA) ===
rem Ensure Transformers for Qwen
if defined FV_JOB echo FVSTEP 9 10 Checking external tools and models
call :logged_externals
if errorlevel 1 goto pip_fail


if defined FV_JOB echo FVSTEP 10 10 Finishing setup
call ".venv\Scripts\python.exe" -m pip install --no-cache-dir --upgrade mutagen
if errorlevel 1 goto pip_fail
if not exist "framevision_run.py" (echo Missing required file: "framevision_run.py" & goto pip_fail)
rem Record date only after option 3 reaches completion.
rem install_date.txt is portable and never copied by the updater.
echo > ".installed_gpu"
if errorlevel 1 goto pip_fail
".venv\Scripts\python.exe" "presets\extra_env\release_upgrade.py" --stamp >>"%FV_INSTALL_LOG%" 2>&1
if errorlevel 1 goto pip_fail
if defined FV_JOB exit /b 0
if exist "framevision_run.py" (
  >>"%FV_INSTALL_LOG%" echo CUDA install complete. Launching FrameVision...
echo CUDA install complete. Launching FrameVision...
  start "" "start.bat"
  echo.
  echo %GREEN%Install finished. Returning to menu...%RST%
  timeout /t 2 >nul
  goto menu
) else (
  echo CUDA install complete, but framevision_run.py is missing; returning to menu.
  pause
  goto menu
)

:pip_fail
if defined FV_JOB (echo Setup step failed. See logs\install.log for details. & exit /b 1)
>>"%FV_INSTALL_LOG%" echo [%DATE% %TIME%] pip_fail
echo.
>>"%FV_INSTALL_LOG%" echo One or more install steps failed.
echo One or more install steps failed.
echo Close all Python apps and retry if DLLs were locked.
pause
goto menu


:end
exit /b 0
rem --- Extra: Install TeaCache and SageAttention ---
if exist ".venv\Scripts\python.exe" (
  rem Try possible package name variants for TeaCache
  call ".venv\Scripts\python.exe" -m pip install --no-cache-dir --upgrade teacache ^
    || call ".venv\Scripts\python.exe" -m pip install --no-cache-dir --upgrade tea-cache ^
    || call ".venv\Scripts\python.exe" -m pip install --no-cache-dir --upgrade tea_cache
  rem Try possible package name variants for SageAttention
  call ".venv\Scripts\python.exe" -m pip install --no-cache-dir --upgrade sageattention ^
    || call ".venv\Scripts\python.exe" -m pip install --no-cache-dir --upgrade sage-attention ^
    || call ".venv\Scripts\python.exe" -m pip install --no-cache-dir --upgrade SageAttention
) else (
  echo( [skip] .venv not found; skipping TeaCache / SageAttention install
)

call :install_mutagen
echo > ".installed_gpu"
if exist "framevision_run.py" (
  >>"%FV_INSTALL_LOG%" echo CUDA install complete. Launching FrameVision...
echo CUDA install complete. Launching FrameVision...
  start "" "start.bat"
  goto end
) else (
  echo CUDA install complete, but framevision_run.py is missing; returning to menu.
  pause
  goto menu
)

:pip_fail
echo.
>>"%FV_INSTALL_LOG%" echo One or more install steps failed.
echo One or more install steps failed.
echo Close all Python apps and retry if DLLs were locked.
pause
goto menu


:end
exit /b 0



call start.bat

:accel_install_sage2
REM === Optional: SageAttention v2/2++ from source (best-effort). Not called by default. ===
setlocal
set "ACCEL_DIR=%~dp0accel_pkgs"
if not exist "%ACCEL_DIR%" mkdir "%ACCEL_DIR%"
where git >nul 2>&1
if errorlevel 1 (
  echo [WARN] Git not found in PATH. Skipping SageAttention v2.
  endlocal & goto :eof
)

if not exist "%ACCEL_DIR%\SageAttention" (
  git clone --depth=1 https://github.com/thu-ml/SageAttention "%ACCEL_DIR%\SageAttention"
) else (
  pushd "%ACCEL_DIR%\SageAttention" && git pull && popd
)
if exist "%ACCEL_DIR%\SageAttention" (
  pushd "%ACCEL_DIR%\SageAttention"
  ".\.venv\Scripts\python" -m pip install -U ninja packaging setuptools wheel
  ".\.venv\Scripts\python" -m pip install -U -r requirements.txt 2>nul
  ".\.venv\Scripts\python" -m pip install -U .
  if errorlevel 1 (
    echo [WARN] SageAttention v2 build failed. Continuing...
  ) else (
    echo [OK] SageAttention v2 installed.
  )
  popd
)

echo.
echo [PAUSE] SageAttention v2 step finished. Press any key to continue...
pause >nu


call start.bat