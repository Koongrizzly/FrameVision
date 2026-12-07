@echo off
setlocal
cd /d "%~dp0"
rem The Python server reserves port 8765 before initializing any shared state.
rem A second launch reuses the existing instance and exits immediately.
if exist "..\environments\miniconda3\python.exe" (
  "..\environments\miniconda3\python.exe" crypto_server.py
) else if exist "environments\miniconda3\python.exe" (
  "environments\miniconda3\python.exe" crypto_server.py
) else (
  where py >nul 2>nul
  if not errorlevel 1 (
    py -3 crypto_server.py
  ) else (
    where python >nul 2>nul
    if not errorlevel 1 (
      python crypto_server.py
    ) else (
      echo No Python found. Install Python or use FrameVision's portable Python.
      pause
      exit /b 1
    )
  )
)
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" pause
exit /b %RC%
