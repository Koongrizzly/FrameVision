param([string]$ConfirmedVersion = "")
$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
$bin = Join-Path $root 'runtime\fv_ace_music'
$runtime = Join-Path $root 'environments\fv_ace_music'
$models = Join-Path $root 'models\ace_music_v1_flash'
$data = Join-Path $root 'data\ace-flash'
$config = Join-Path $root 'presets\setsave\ace_music_config'
$logs = Join-Path $root 'logs'
$version = $null
$releaseApi = 'https://api.github.com/repos/ACE-Music/ACE-Music-V1-Flash/releases/latest'
$exe = Join-Path $bin 'acemusic.exe'
$stamp = (Get-Date -Format 'yyyyMMdd_HHmmss') + '_' + [guid]::NewGuid().ToString('N').Substring(0,8)
$stage = Join-Path $bin ('install_stage_' + $stamp)
$log = Join-Path $logs ('ace_music_install_' + $stamp + '.log')
$env:ACEMUSIC_RUNTIME_DIR = $runtime
$env:XDG_CONFIG_HOME = $config
$env:HF_HOME = Join-Path $root 'models\.hf_cache'
$env:HF_HUB_CACHE = Join-Path $env:HF_HOME 'hub'
$env:UV_CACHE_DIR = Join-Path $root 'environments\.uv_cache'
$env:PIP_CACHE_DIR = Join-Path $root 'environments\.pip_cache'
Remove-Item Env:ACEMUSIC_PYTHON -ErrorAction SilentlyContinue
foreach ($p in @($bin,$models,$data,$logs,(Join-Path $root 'output\audio\ace_music'),$env:HF_HOME,$env:UV_CACHE_DIR)) { [IO.Directory]::CreateDirectory($p) | Out-Null }
function Say([string]$message) { Write-Host $message; Add-Content -LiteralPath $log -Value $message -Encoding UTF8 }
function Run-Ace([string]$program,[string[]]$arguments) {
    Say ('> ' + $program + ' ' + ($arguments -join ' '))
    $old = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & $program @arguments 2>&1 | ForEach-Object { Say ([string]$_) }
        $rc = $LASTEXITCODE
    } finally { $ErrorActionPreference = $old }
    if ($rc -ne 0) { throw "Command failed (exit $rc): $($arguments -join ' ')" }
}
function Get-Version([string]$program) {
    $v = & $program --version
    if ($LASTEXITCODE -ne 0) { throw 'Version check failed' }
    Say ($v -join ' ')
    return ($v -join ' ')
}
function Read-Version([string]$value) {
    $m = [regex]::Match($value.Trim(), '^(?:acemusic(?:\.exe)?\s+)?v?(\d+\.\d+\.\d+)(?:[ \t]+\(ACE Music(?: [^()\r\n]+)?\))?$', 'IgnoreCase')
    if (-not $m.Success) { throw "Unsupported version string: $value" }
    return [version]$m.Groups[1].Value
}
function Get-LatestRelease {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $release = Invoke-RestMethod -Uri $releaseApi -Headers @{ 'User-Agent' = 'FrameVision-ACE'; 'Accept' = 'application/vnd.github+json' } -TimeoutSec 30
    if ($release.draft -ne $false -or $release.prerelease -ne $false -or $release.tag_name -notmatch '^v(\d+\.\d+\.\d+)$') {
        throw 'Latest release is not a supported stable version.'
    }
    $target = Read-Version ([string]$release.tag_name)
    $asset = @($release.assets | Where-Object { $_.name -ceq 'acemusic-windows-amd64.zip' })
    if ($asset.Count -ne 1 -or $asset[0].digest -notmatch '^sha256:[0-9a-f]{64}$') {
        throw 'Official Windows CLI or SHA256 unavailable. Existing installation left intact.'
    }
    $url = "https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/download/$($release.tag_name)/acemusic-windows-amd64.zip"
    if ($asset[0].browser_download_url -cne $url -or $asset[0].state -ne 'uploaded') {
        throw 'Unexpected release asset URL or upload state.'
    }
    return @{ Version = $target; Url = $url; Hash = $asset[0].digest.Substring(7); Size = $asset[0].size }
}
function Assert-Stopped {
    # Refuse to kill arbitrary Python processes. Detect processes belonging to this install.
    $active = @(Get-CimInstance Win32_Process | Where-Object {
        ($_.ExecutablePath -and ($_.ExecutablePath -ieq $exe -or $_.ExecutablePath.StartsWith($runtime+'\',[StringComparison]::OrdinalIgnoreCase))) -or
        ($_.Name -match '^(pythonw?|acemusic)(\.exe)?$' -and $_.CommandLine -and $_.CommandLine.IndexOf($runtime,[StringComparison]::OrdinalIgnoreCase) -ge 0)
    })
    if ($active.Count) { throw ('ACE Music processes are still running: ' + (($active | ForEach-Object { $_.ProcessId }) -join ', ')) }
}
# Queue safety uses the same job directory and pause flag as FrameVision Worker.
$pause = Join-Path $root 'presets\setsave\queue_processing_paused.flag'
$heartbeat = Join-Path $logs 'worker_heartbeat.txt'
$workerScript = Join-Path $root 'helpers\worker.py'
$workerStopped = $false
$freezeHeartbeat = $null
$maintenanceStarted = $false
function Queue-Count([string]$state) {
    $dir = Join-Path $root "jobs\$state"
    if (-not (Test-Path -LiteralPath $dir)) { return 0 }
    return @(Get-ChildItem -LiteralPath $dir -File -Filter '*.json' | Where-Object {
        $_.Name -notmatch '^(?:_)|\.(?:progress|meta)\.json$'
    }).Count
}
function Find-FrameVisionWorkers {
    # Match the Python script argument, not an arbitrary command line substring.
    # QueueSystem.start_worker passes the absolute helpers/worker.py path.
    $pathPattern = [regex]::Escape($workerScript.Replace('/','\'))
    $pattern = '^\s*(?:"[^"]+"|\S+)\s+(?:-u\s+)?(?:"' + $pathPattern + '"|' + $pathPattern + ')\s*$'
    $relative = '^\s*(?:"[^"]+"|\S+)\s+(?:-u\s+)?(?:"(?:\.\\)?helpers\\worker\.py"|(?:\.\\)?helpers\\worker\.py)\s*$'
    return @(Get-CimInstance Win32_Process | Where-Object {
        $_.Name -match '^pythonw?\.exe$' -and $_.CommandLine -and
        (($_.CommandLine.Replace('/','\') -match $pattern) -or
         ($_.ExecutablePath -and $_.ExecutablePath.StartsWith($root+'\',[StringComparison]::OrdinalIgnoreCase) -and $_.CommandLine.Replace('/','\') -match $relative))
    })
}
function Heartbeat-Ticks {
    if (Test-Path -LiteralPath $heartbeat) { return (Get-Item -LiteralPath $heartbeat).LastWriteTimeUtc.Ticks }
    return 0L
}
function Queue-Notice([string]$message,[string]$title,[string]$buttons='OK',[string]$icon='Information') {
    Add-Type -AssemblyName System.Windows.Forms
    return [System.Windows.Forms.MessageBox]::Show($message,$title,
        [System.Windows.Forms.MessageBoxButtons]$buttons,[System.Windows.Forms.MessageBoxIcon]$icon)
}
function User-Cancelled {
    try {
        if ([Console]::KeyAvailable) {
            return [Console]::ReadKey($true).Key -eq [ConsoleKey]::Q
        }
    } catch { }
    return $false
}
function Assert-QueueFrozen {
    if (-not (Test-Path -LiteralPath $pause)) { throw 'Queue was resumed during maintenance. Aborting safely.' }
    if ((Queue-Count 'running') -gt 0) { throw 'A running job appeared. Aborting safely.' }
    if (@(Find-FrameVisionWorkers).Count -gt 0) { throw 'Worker restarted during maintenance. Aborting safely.' }
    if ($null -ne $freezeHeartbeat -and (Heartbeat-Ticks) -gt $freezeHeartbeat) { throw 'Worker heartbeat advanced during maintenance. Aborting safely.' }
}
function Stop-FrameVisionForUpdate {
    $warned = $false
    $last = ''
    # Do not cancel jobs or pause an active queue for the user.
    while ($true) {
        $running = Queue-Count 'running'
        $pending = Queue-Count 'pending'
        $paused = Test-Path -LiteralPath $pause
        if ($running -eq 0 -and ($pending -eq 0 -or $paused)) { break }
        $status = "Queue busy: $running running, $pending pending (paused: $paused). Finish, pause or stop jobs in Queue. Press Q in this console to cancel the update."
        if ($status -ne $last) { Say $status; $last = $status }
        if (-not $warned) {
            $warned = $true
            $answer = Queue-Notice "The queue is working. Finish, pause or stop your jobs in FrameVision's Queue tab first. A paused queue must finish its current active job. The updater will wait and continue automatically once it is safe. Click Cancel to abandon the update." 'ACE Music - Queue busy' 'OKCancel' 'Warning'
            if ($answer -eq 'Cancel') { return $false }
        }
        if (User-Cancelled) { return $false }
        Start-Sleep -Seconds 1
    }
    # Keep pending jobs queued. Freeze the queue even when it was empty, so
    # a new submission cannot race the update. Leave paused until normal restart.
    [IO.Directory]::CreateDirectory((Split-Path -Parent $pause)) | Out-Null
    if (-not (Test-Path -LiteralPath $pause)) {
        $f = [IO.File]::Open($pause,[IO.FileMode]::OpenOrCreate,[IO.FileAccess]::Write,[IO.FileShare]::ReadWrite)
        $f.Dispose()
    }
    $script:maintenanceStarted = $true
    Say 'Queue paused for maintenance. Waiting for worker to acknowledge the pause.'
    $workers = @(Find-FrameVisionWorkers)
    if ($workers.Count -gt 1) { throw 'Multiple matching workers detected. No worker was terminated.' }
    if ($workers.Count -eq 0) {
        # A fresh heartbeat without a positively identified process is ambiguous.
        $ticks = Heartbeat-Ticks
        if ($ticks -gt 0 -and ([DateTime]::UtcNow.Ticks - $ticks) -lt [TimeSpan]::FromSeconds(12).Ticks) {
            throw 'Worker heartbeat is recent but the exact worker process could not be identified. No worker was terminated.'
        }
        $script:freezeHeartbeat = Heartbeat-Ticks
        Assert-QueueFrozen
        Say 'No running FrameVision worker detected.'
        return $true
    }
    $worker = $workers[0]
    # The worker writes the heartbeat at the top of each idle loop. Require two
    # fresh ticks after the pause. A long-running job never gets killed by us.
    $lastTick = Heartbeat-Ticks
    $advances = 0
    $deadline = (Get-Date).AddSeconds(30)
    while ($advances -lt 2) {
        if (User-Cancelled) { return $false }
        if (-not (Test-Path -LiteralPath $pause)) { throw 'Queue was resumed. Please pause it before updating.' }
        $current = @(Find-FrameVisionWorkers)
        if ($current.Count -eq 0) { $script:freezeHeartbeat = Heartbeat-Ticks; Assert-QueueFrozen; return $true }
        if ($current.Count -ne 1 -or $current[0].ProcessId -ne $worker.ProcessId -or $current[0].CreationDate -ne $worker.CreationDate) {
            throw 'Worker identity changed while waiting. No worker was terminated.'
        }
        if ((Queue-Count 'running') -gt 0) {
            $advances = 0
            $lastTick = Heartbeat-Ticks
            # A job claimed during the pause transition must finish first.
            $deadline = (Get-Date).AddSeconds(30)
        } else {
            $tick = Heartbeat-Ticks
            if ($tick -gt $lastTick) { $advances++; $lastTick = $tick }
            if ((Get-Date) -ge $deadline) { throw 'Worker did not acknowledge the pause. No worker was terminated.' }
        }
        Start-Sleep -Milliseconds 500
    }
    $current = @(Find-FrameVisionWorkers)
    if ($current.Count -ne 1 -or $current[0].ProcessId -ne $worker.ProcessId -or $current[0].CreationDate -ne $worker.CreationDate) {
        throw 'Worker identity changed before shutdown.'
    }
    if (-not (Test-Path -LiteralPath $pause) -or (Queue-Count 'running') -gt 0) { throw 'Queue is no longer safely paused.' }
    Say "Terminating idle FrameVision Worker PID $($worker.ProcessId)."
    $process = Get-Process -Id $worker.ProcessId -ErrorAction Stop
    # Hold a handle to the exact process; stop only that process, not its tree.
    $null = $process.Handle
    $check = @(Find-FrameVisionWorkers)
    if ($check.Count -ne 1 -or $check[0].ProcessId -ne $worker.ProcessId -or $check[0].CreationDate -ne $worker.CreationDate -or (Queue-Count 'running') -gt 0 -or -not (Test-Path -LiteralPath $pause)) {
        throw 'Worker/queue changed before termination.'
    }
    Stop-Process -InputObject $process -ErrorAction Stop
    $script:workerStopped = $true
    if (-not $process.WaitForExit(15000)) { throw 'Worker did not exit.' }
    $script:freezeHeartbeat = Heartbeat-Ticks
    Assert-QueueFrozen
    Say 'FrameVision Worker stopped. Pending jobs have been preserved.'
    return $true
}
function Patch-Exact([string]$file,[string]$old,[string]$new) {
    $matches = @(Get-ChildItem -LiteralPath $runtime -Recurse -File -Filter $file | Where-Object { $_.FullName -match ('[\\/]site-packages[\\/]acemusic[\\/]backend[\\/]pytorch[\\/]'+[regex]::Escape($file)+'$') })
    if ($matches.Count -ne 1) { Say "Compatibility probe: $file count=$($matches.Count); no change"; return }
    $p = $matches[0].FullName
    $s = [IO.File]::ReadAllText($p)
    if ($s.Contains($new)) { Say "$file already patched"; return }
    $count = [regex]::Matches($s,[regex]::Escape($old)).Count
    if ($count -eq 1) { [IO.File]::WriteAllText($p,$s.Replace($old,$new),(New-Object System.Text.UTF8Encoding($false))); Say "Applied exact legacy compatibility guard: $file" }
    else { Say "Compatibility probe: $file has $count exact legacy matches; left unchanged" }
}

# Only direct siblings with the exact suffix generated by this updater qualify.
# Directory.Delete does not traverse nested directory junctions. Never accept
# a junction or symlink as the backup root itself.
function Clear-AceRuntimeBackups {
    $parent = [IO.Path]::GetDirectoryName($runtime)
    $pattern = '^fv_ace_music\.(previous|failed)_[0-9]{8}_[0-9]{6}_[0-9a-f]{8}$'
    foreach ($dir in (Get-ChildItem -LiteralPath $parent -Directory -Force -Filter 'fv_ace_music.*')) {
        if ($dir.Name -cnotmatch $pattern) { continue }
        if ($dir.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            Say "Skipping linked ACE environment: $($dir.FullName)"
            continue
        }
        try {
            [IO.Directory]::Delete($dir.FullName, $true)
            Say "Removed obsolete ACE environment: $($dir.FullName)"
        } catch {
            Say "Cleanup warning for $($dir.FullName): $($_.Exception.Message) Will retry after a successful update."
        }
    }
}

$back = @{}
$created = @()
$lock = $null
$exitCode = 1
try {
    $lock = [IO.File]::Open((Join-Path $bin 'install.lock'),[IO.FileMode]::OpenOrCreate,[IO.FileAccess]::ReadWrite,[IO.FileShare]::None)
    Say "ACE Music Flash updater | $log"
    Say "Song/session library: $data (selected by the FrameVision GUI and worker)."
    if ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64') { throw 'Windows x64 required' }
    $installed = $null
    if (Test-Path -LiteralPath $exe) { $installed = Read-Version (Get-Version $exe) }
    $latest = Get-LatestRelease
    $version = $latest.Version
    $marker = Join-Path $runtime ('.fv_runtime_' + $version.ToString())
    Say "Installed: $installed | Latest stable: $version"
    if ($null -ne $installed -and $installed -gt $version) {
        Say 'Installed version is newer than latest stable; no downgrade.'
        $exitCode = 0
        if ($ConfirmedVersion) { $null = Queue-Notice 'Installed version is newer than the latest stable release. No downgrade.' 'ACE Music' }
    } elseif ($installed -eq $version -and (Test-Path -LiteralPath $marker)) {
        Say 'Already up to date. No files or services changed.'
        $exitCode = 0
        if ($ConfirmedVersion) { $null = Queue-Notice 'ACE Music is already up to date.' 'ACE Music' }
    } else {
        if ($installed -eq $version) { Say 'Current CLI has no completed runtime marker; preparing runtime repair.' }
        Say 'This will install the official CLI and rebuild its managed Python runtime.'
        Say 'Existing models, songs and FrameVision presets will be retained. Old ACE environment backups will be removed only after successful installation.'
        if ($ConfirmedVersion -ne $version.ToString()) {
            $confirmation = Queue-Notice "Install ACE Music v$version? The updater will wait for the queue to be safe, stop the idle worker, and update the CLI and Python runtime. Your models and queued jobs are kept. Afterward you must close FrameVision completely and start it normally (not Settings > Restart)." 'ACE Music - Install update' 'YesNo' 'Question'
            if ($confirmation -ne 'Yes') {
                Say 'Cancelled. No changes made.'
                $exitCode = 0
                exit 0
            }
        } else { Say "Version $version confirmed in FrameVision." }
        if (-not (Stop-FrameVisionForUpdate)) {
            Say 'Update cancelled. No installation files changed.'
            if ($maintenanceStarted) { Say 'Queue remains paused. Resume it in FrameVision when ready.'; try { $null = Queue-Notice 'Update cancelled. The queue stays paused; resume it when ready.' 'ACE Music' } catch { } }
            $exitCode = 0
            exit 0
        }
        Assert-QueueFrozen
        # The independent worker may leave Flash resident. Stop it explicitly.
        if (Test-Path -LiteralPath $exe) {
            try { Run-Ace $exe @('service','stop') }
            catch { Say ('Service stop returned an error; checking actual processes: ' + $_.Exception.Message) }
        }
        $deadline = (Get-Date).AddSeconds(30)
        while ($true) {
            try { Assert-Stopped; break }
            catch {
                if ((Get-Date) -ge $deadline) { throw }
                Start-Sleep -Seconds 1
            }
        }
        $resident = Join-Path $bin 'queue_resident.json'
        if (Test-Path -LiteralPath $resident) { Remove-Item -LiteralPath $resident }
        Assert-QueueFrozen
        [IO.Directory]::CreateDirectory($stage) | Out-Null
        $archive = Join-Path $stage 'acemusic-windows-amd64.zip'
        Say "Downloading official Windows CLI v$version (not the desktop GUI)"
        Invoke-WebRequest -UseBasicParsing -Uri $latest.Url -OutFile $archive
        if ((Get-Item -LiteralPath $archive).Length -ne $latest.Size) { throw 'Release asset size mismatch' }
        if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ine $latest.Hash) { throw 'Release SHA256 mismatch' }
        Expand-Archive -LiteralPath $archive -DestinationPath (Join-Path $stage 'unpacked')
        $candidates = @(Get-ChildItem -LiteralPath (Join-Path $stage 'unpacked') -Filter acemusic.exe -Recurse -File)
        if ($candidates.Count -ne 1) { throw 'Expected exactly one CLI executable' }
        if ((Read-Version (Get-Version $candidates[0].FullName)) -ne $version) { throw 'Downloaded executable version mismatch' }
        Assert-QueueFrozen
        Assert-Stopped
        # Backup by rename so venv paths are restored exactly on rollback.
        foreach ($p in @($exe,$runtime,$config)) {
            if (Test-Path -LiteralPath $p) {
                $dest = $p + '.previous_' + $stamp
                Move-Item -LiteralPath $p -Destination $dest
                $back[$p] = $dest
            }
            $created += $p
        }
        # Preserve the configuration for the upgraded service without altering its backup.
        if ($back.ContainsKey($config)) { Copy-Item -LiteralPath $back[$config] -Destination $config -Recurse }
        else { [IO.Directory]::CreateDirectory($config) | Out-Null }
        Copy-Item -LiteralPath $candidates[0].FullName -Destination $exe
        Assert-QueueFrozen
        Run-Ace $exe @('setup')
        Assert-QueueFrozen
        Patch-Exact 'lm_plugin.py' 'if not current_platform.is_musa():' "if not callable(getattr(current_platform, 'is_musa', None)) or not current_platform.is_musa():"
        Patch-Exact 'lm.py' 'return bool(getattr(platform, "is_musa", lambda: False)())' 'return bool(callable(getattr(platform, "is_musa", None)) and getattr(platform, "is_musa")())'
        $packages = @(Get-ChildItem -LiteralPath $runtime -Recurse -Directory -Filter 'acemusic-*.dist-info')
        if ($packages.Count -eq 0) { throw 'Managed runtime has no ACE Music package metadata' }
        foreach ($pkg in $packages) { Say ('Runtime package: ' + $pkg.FullName); Get-Content -LiteralPath (Join-Path $pkg.FullName 'METADATA') | Where-Object { $_ -match '^(Name|Version):' } | ForEach-Object { Say $_ } }
        Assert-QueueFrozen
        Run-Ace $exe @('download','--models',$models,'--source','auto')
        Assert-QueueFrozen
        Run-Ace $exe @('hardware')
        Assert-QueueFrozen
        Set-Content -LiteralPath $marker -Value "v$version setup/download/hardware completed $stamp" -Encoding ASCII
        # Commit before cleanup. A cleanup or notification error must never
        # move the working installation aside after its backup is gone.
        $created = @()
        $exitCode = 0
        try { Clear-AceRuntimeBackups }
        catch { Write-Warning ("ACE environment cleanup skipped: " + $_.Exception.Message) }
        Say 'Upgrade completed.'
        Say 'CLOSE FRAMEVISION COMPLETELY and start it normally. Do NOT use Settings > Restart. Resume the queue after normal startup.'
        try { $null = Queue-Notice "ACE Music v$version update completed. Close FrameVision COMPLETELY and start it normally to restart its worker. Do NOT use Restart in the Settings tab. The queue stays paused; resume it after normal startup." 'ACE Music - Update complete' } catch { Say ('Completion dialog unavailable: ' + $_.Exception.Message) }
    }
} catch {
    if ($exitCode -eq 0) {
        Write-Warning ("Post-update notification or logging failed: " + $_.Exception.Message)
        exit 0
    }
    Say ('ERROR: ' + $_.Exception.Message)
    if ($created.Count) {
        Say 'Rolling back executable, runtime and configuration.'
        try {
            Assert-QueueFrozen
            Assert-Stopped
            $restore = @($created)
            [array]::Reverse($restore)
            foreach ($p in $restore) {
                try {
                    if (Test-Path -LiteralPath $p) { Move-Item -LiteralPath $p -Destination ($p+'.failed_'+$stamp) }
                    if ($back.ContainsKey($p)) { Move-Item -LiteralPath $back[$p] -Destination $p; Say "Restored $p" }
                } catch {
                    Say "ROLLBACK INCOMPLETE for ${p}: $($_.Exception.Message)"
                    if ($back.ContainsKey($p)) { Say "Recovery: $($back[$p]) -> $p" }
                }
            }
        } catch { Say ('ROLLBACK INCOMPLETE: ' + $_.Exception.Message); foreach ($p in $back.Keys) { Say "Recovery: $($back[$p]) -> $p" } }
    }
    if ($maintenanceStarted) {
        Say 'Update failed. Queue remains paused. Check the log and rollback results before using ACE again. Close FrameVision completely and start normally to restart its worker; do not use Settings > Restart.'
        try { $null = Queue-Notice "The update failed. The queue remains paused. Check the installer log for rollback results before using ACE again. Close FrameVision completely and start normally to restart its worker; do not use Settings > Restart." 'ACE Music - Update failed' 'OK' 'Warning' } catch { }
    } elseif ($ConfirmedVersion) {
        try { $null = Queue-Notice "Update failed before maintenance. Nothing was replaced. Log: $log" 'ACE Music - Update failed' 'OK' 'Warning' } catch { }
    }
} finally {
    if ($lock) { $lock.Dispose() }
    if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue }
    Say "Finished with exit code $exitCode. Log: $log"
}
exit $exitCode
