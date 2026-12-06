@echo off
setlocal EnableExtensions
set "ROOT=%~dp0"
cd /d "%ROOT%"
if not exist "%ROOT%logs\" mkdir "%ROOT%logs"
:choose_log
set "RUN_ID=%RANDOM%-%RANDOM%"
set "START_LOG=%ROOT%logs\startup-%RUN_ID%.log"
if exist "%START_LOG%" goto choose_log
>>"%START_LOG%" echo ===== Launcher entered %DATE% %TIME% =====
if errorlevel 1 (
  echo ERROR: Cannot write startup log: "%START_LOG%"
  exit /b 1
)
>>"%START_LOG%" echo Root: "%ROOT%"

set "PYTHONFAULTHANDLER=1"
set "PYTHONUNBUFFERED=1"
set FV_REALSR_GPU_ID=0
set FV_REALSR_JOBS=1:2:2


rem --- Ensure legacy .\bin points to .\presets\bin (ffmpeg etc.) ---
if exist "presets\bin" (
  if not exist "bin" (
    mklink /J "bin" "presets\bin" >nul 2>nul
  )
)

rem --- Only run app if venv + install flag + entry exist ---
set "HAVE_VENV="
if exist .venv\Scripts\python.exe set "HAVE_VENV=1"

set "HAVE_INSTALL_FLAG="
if exist .installed_cpu  set "HAVE_INSTALL_FLAG=1"
if exist .installed_gpu  set "HAVE_INSTALL_FLAG=1"
if exist .installed_core set "HAVE_INSTALL_FLAG=1"

set "HAVE_ENTRY="
if exist framevision_run.py set "HAVE_ENTRY=1"

>>"%START_LOG%" echo Preflight: venv=%HAVE_VENV% install_flag=%HAVE_INSTALL_FLAG% entry=%HAVE_ENTRY%
if not defined HAVE_VENV goto do_install
if not defined HAVE_INSTALL_FLAG goto do_install
if not defined HAVE_ENTRY goto do_install

rem --- Self-heal: ensure psutil is present in the venv ---
".venv\Scripts\python.exe" -c "import psutil" >>"%START_LOG%" 2>&1
if errorlevel 1 (
  echo Missing 'psutil' in venv. Installing...
  ".venv\Scripts\python.exe" -m pip install --no-cache-dir --upgrade "psutil>=5.9" >>"%START_LOG%" 2>&1
)

rem --- One-time v2.6 full-install migration (before starting the worker) ---
if exist "presets\extra_env\release_upgrade.py" (
  ".venv\Scripts\python.exe" "presets\extra_env\release_upgrade.py"
  if errorlevel 1 exit /b 0
)

rem --- Start worker (optional)
if not exist logs mkdir logs
set "WORKER="
if exist framevision_worker.py set "WORKER=framevision_worker.py"
if not defined WORKER if exist worker\framevision_worker.py set "WORKER=worker\framevision_worker.py"
if not defined WORKER if exist helpers\worker.py set "WORKER=helpers\worker.py"
if not defined WORKER if exist scripts\framevision_worker.py set "WORKER=scripts\framevision_worker.py"
if not defined WORKER goto worker_done
rem --- Check actual process identity, not heartbeat age ---
".venv\Scripts\python.exe" -c "import os,sys,psutil; root=os.path.normcase(os.path.realpath(os.getcwd())); targets={os.path.normcase(os.path.realpath(os.path.join(root,x))) for x in ('framevision_worker.py','worker/framevision_worker.py','helpers/worker.py','scripts/framevision_worker.py')}; exec('for p in psutil.process_iter():\n try:\n  a=p.cmdline()\n  if not a or not os.path.basename(a[0]).lower().startswith(\'python\'): continue\n  for x in a[1:]:\n   if os.path.basename(x).lower() not in (\'worker.py\',\'framevision_worker.py\'): continue\n   path=os.path.normcase(os.path.realpath(x if os.path.isabs(x) else os.path.join(p.cwd(),x)))\n   if path in targets: sys.exit(10)\n except (psutil.NoSuchProcess,psutil.AccessDenied,psutil.ZombieProcess): continue'); sys.exit(0)" >>"%START_LOG%" 2>&1
set "WORKER_CHECK=%ERRORLEVEL%"
if "%WORKER_CHECK%"=="10" (
  echo [Worker info] Worker already running.
  goto worker_done
)
if not "%WORKER_CHECK%"=="0" (
  echo [WARN] Worker check failed. Not starting another worker.
  goto worker_done
)
start "" /MIN ".venv\Scripts\python.exe" "%WORKER%" 1>>"logs\worker.log" 2>&1
:worker_done

>>"%START_LOG%" echo.
>>"%START_LOG%" echo ===== Startup %DATE% %TIME% =====
>>"%START_LOG%" echo Launching Python entry point
set "OUTPUT_LOG=%ROOT%logs\startup-output-%RUN_ID%.log"
".venv\Scripts\python.exe" -X faulthandler -u framevision_run.py >>"%OUTPUT_LOG%" 2>&1
set "APP_EXIT=%ERRORLEVEL%"
>>"%START_LOG%" echo ===== Exit %DATE% %TIME% code=%APP_EXIT% =====
exit /b %APP_EXIT%

:do_install
>>"%START_LOG%" echo Preflight incomplete - invoking installer
if exist install_menu.bat (
  call install_menu.bat
  goto :eof
)
echo Installer not found (install_menu.bat missing).
echo Place start.bat and install_menu.bat in your FrameVision folder.
goto :eof
