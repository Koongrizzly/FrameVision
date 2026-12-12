@echo off
setlocal EnableExtensions DisableDelayedExpansion
rem FrameVision ACE Music V1 Flash Windows installer (portable, no global Python).
for %%I in ("%~dp0..\..") do set "FV_ROOT=%%~fI"
set "FV_BIN=%FV_ROOT%\runtime\fv_ace_music"
set "FV_ENV=%FV_ROOT%\environments\fv_ace_music"
set "FV_MODELS=%FV_ROOT%\models\ace_music_v1_flash"
set "FV_OUTPUT=%FV_ROOT%\output\audio\ace_music"
set "FV_LOGS=%FV_ROOT%\logs"
set "ACEMUSIC_RUNTIME_DIR=%FV_ENV%"
set "XDG_CONFIG_HOME=%FV_ROOT%\presets\setsave\ace_music_config"
set "HF_HOME=%FV_ROOT%\models\.hf_cache"
set "HF_HUB_CACHE=%HF_HOME%\hub"
set "UV_CACHE_DIR=%FV_ROOT%\environments\.uv_cache"
set "PIP_CACHE_DIR=%FV_ROOT%\environments\.pip_cache"
for %%D in ("%FV_BIN%" "%FV_ENV%" "%FV_MODELS%" "%FV_OUTPUT%" "%FV_LOGS%" "%XDG_CONFIG_HOME%" "%HF_HOME%" "%UV_CACHE_DIR%") do if not exist "%%~D" mkdir "%%~D"
set "ACE_EXE=%FV_BIN%\acemusic.exe"
set "ACE_ARCHIVE=%FV_BIN%\acemusic-windows-amd64.zip"
set "ACE_SHA=%ACE_ARCHIVE%.sha256"
set "ACE_URL=https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/download/v0.1.0"
set "ACE_LOG=%FV_LOGS%\ace_music_install.log"
echo.
echo ============================================================
echo  ACE Music Flash installer - LIVE PROGRESS
echo ============================================================
echo.
echo Installation log: "%ACE_LOG%"
echo Previous runs can be inspected in the log directory.
echo.
echo [%DATE% %TIME%] Started >> "%ACE_LOG%"
call :main
set "CODE=%ERRORLEVEL%"
echo [%DATE% %TIME%] Finished, exit code %CODE% >> "%ACE_LOG%"
echo.
if not "%CODE%"=="0" echo Installation failed with code %CODE%. Check the visible error above.
if "%CODE%"=="0" echo ACE Music install completed. Open helpers\ace_music_gui.py through FrameVision.
pause
exit /b %CODE%

:main
echo FrameVision ACE Music V1 Flash - 2026-12-11
echo [1/6] Checking Windows prerequisites...
if /i not "%PROCESSOR_ARCHITECTURE%"=="AMD64" (echo ERROR: Windows x64 required.&exit /b 2)
where powershell.exe >nul 2>nul || (echo ERROR: Windows PowerShell required for verified HTTPS download.&exit /b 2)
if not exist "%ACE_EXE%" (
  echo [2/6] Downloading verified upstream CLI v0.1.0...
  echo This stage shows PowerShell download progress.
  powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop';$ProgressPreference='Continue';$base='%ACE_URL%';Invoke-WebRequest -UseBasicParsing -Uri ($base+'/acemusic-windows-amd64.zip') -OutFile '%ACE_ARCHIVE%';Invoke-WebRequest -UseBasicParsing -Uri ($base+'/acemusic-windows-amd64.zip.sha256') -OutFile '%ACE_SHA%';$want=((Get-Content -Raw '%ACE_SHA%').Trim() -split '\s+')[0].ToLowerInvariant();$got=(Get-FileHash -Algorithm SHA256 '%ACE_ARCHIVE%').Hash.ToLowerInvariant();if($want -ne $got){throw 'SHA256 checksum mismatch'};Add-Type -AssemblyName System.IO.Compression.FileSystem;[System.IO.Compression.ZipFile]::ExtractToDirectory('%ACE_ARCHIVE%','%FV_BIN%\unpacked');$exe=Get-ChildItem -LiteralPath '%FV_BIN%\unpacked' -Filter acemusic.exe -Recurse | Select-Object -First 1;if(!$exe){throw 'No acemusic.exe in verified archive'};Copy-Item -LiteralPath $exe.FullName -Destination '%ACE_EXE%' -Force;Remove-Item -LiteralPath '%FV_BIN%\unpacked' -Force -Recurse"
  if errorlevel 1 (echo ERROR: Verified executable download failed.&exit /b 3)
)
echo [3/6] Checking ACE Music executable...
"%ACE_EXE%" --version || exit /b 4
echo [4/6] Preparing isolated Python/CUDA inference environment in %FV_ENV% ...
echo This may take time. ACE Music setup output will appear below.
"%ACE_EXE%" setup || exit /b 5
echo [5/6] Applying verified vLLM CUDA compatibility patch...
rem Only patch the exact ACE Music v0.1.0 MUSA guard seen in the user traceback.
rem No system Python and no extra helper scripts are required.
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $files=@(Get-ChildItem -LiteralPath '%FV_ENV%' -Filter lm_plugin.py -File -Recurse | Where-Object { $_.FullName -match '[\\/]site-packages[\\/]acemusic[\\/]backend[\\/]pytorch[\\/]lm_plugin[.]py$' }); if($files.Count -ne 1){ throw ('Expected exactly one ACE Music plugin; found '+$files.Count) }; $p=$files[0].FullName; $s=[System.IO.File]::ReadAllText($p); $old='if not current_platform.is_musa():'; $new='if not callable(getattr(current_platform, '+[char]39+'is_musa'+[char]39+', None)) or not current_platform.is_musa():'; if($s.Contains($new)){ Write-Host 'Compatibility patch already applied.'; exit 0 }; $count=([regex]::Matches($s,[regex]::Escape($old))).Count; if($count -ne 1){ throw ('Unsafe to patch unexpected upstream source, matches='+$count) }; $t=$s.Replace($old,$new); $temp=$p+'.fvpatch.tmp'; try { [System.IO.File]::WriteAllText($temp,$t,(New-Object System.Text.UTF8Encoding($false))); Move-Item -LiteralPath $temp -Destination $p -Force } finally { if(Test-Path -LiteralPath $temp){Remove-Item -LiteralPath $temp -Force} }; Write-Host 'MUSA guard patched for NVIDIA CUDA (no model changes).'"
if errorlevel 1 (echo ERROR: ACE Music compatibility patch failed. See the error above.&exit /b 8)
rem Guard the second MUSA probe in the actual language-model module.
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $files=@(Get-ChildItem -LiteralPath '%FV_ENV%' -Filter lm.py -File -Recurse | Where-Object { $_.FullName -match '[\\/]site-packages[\\/]acemusic[\\/]backend[\\/]pytorch[\\/]lm[.]py$' }); if($files.Count -ne 1){ throw ('Expected exactly one ACE Music lm.py; found '+$files.Count) }; $p=$files[0].FullName; $s=[System.IO.File]::ReadAllText($p); $q=[char]34; $old='return bool(getattr(platform, '+$q+'is_musa'+$q+', lambda: False)())'; $new='return bool(callable(getattr(platform, '+$q+'is_musa'+$q+', None)) and getattr(platform, '+$q+'is_musa'+$q+')())'; if($s.Contains($new)){ Write-Host 'Second MUSA guard already patched.'; exit 0 }; if(([regex]::Matches($s,[regex]::Escape($old))).Count -ne 1){ throw 'Unexpected lm.py source; no changes made' }; $t=$s.Replace($old,$new); $tmp=$p+'.fvpatch.tmp'; try { [System.IO.File]::WriteAllText($tmp,$t,(New-Object System.Text.UTF8Encoding($false))); Move-Item -LiteralPath $tmp -Destination $p -Force } finally { if(Test-Path -LiteralPath $tmp){Remove-Item -LiteralPath $tmp -Force} }; Write-Host 'Second MUSA guard patched.'"
if errorlevel 1 (echo ERROR: Second ACE Music compatibility patch failed.&exit /b 8)
echo [6/6] Downloading model files to %FV_MODELS% ...
echo Model downloader output will appear below. Download speed varies by server.
"%ACE_EXE%" download --models "%FV_MODELS%" --source auto || exit /b 6
echo Checking hardware configuration...
"%ACE_EXE%" hardware || exit /b 7
echo All steps succeeded. No global installation was made.
exit /b 0
