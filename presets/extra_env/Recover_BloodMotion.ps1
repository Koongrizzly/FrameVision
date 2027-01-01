param([switch]$Gui)
if ($Gui) { [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false) }
function Confirm-Server([string]$action,[int]$target,[string]$question) {
    if (!$Gui) {return (Read-Host $question)}
    [Console]::WriteLine("FV_CONFIRM $action $target")
    [Console]::Out.Flush()
    return [Console]::ReadLine()
}
$ErrorActionPreference='Stop'
$root=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$lock=Join-Path $root 'temp\runtime\gpu_locks\llm.lock'
$logs=Join-Path $root 'logs'
[void][IO.Directory]::CreateDirectory($logs)
$log=Join-Path $logs 'bloodmotion_recovery.log'
function Report([string]$text) {
    Write-Host $text
    Add-Content -LiteralPath $log -Value ("$(Get-Date -Format s) $text") -Encoding UTF8
}
function List-Owners {
    Get-NetTCPConnection -State Listen -ErrorAction Stop | Where-Object { $_.LocalPort -eq 10100 } | Select-Object -ExpandProperty OwningProcess -Unique
}
function Check-Port {
    $owners=@(List-Owners)
    if (!$owners.Count) { Report 'Port 10100 is free.'; return }
    foreach ($id in $owners) {
        $service=Find-Server $id
        Report "Port 10100 listener: $($service.Name) PID $id. Path: $($service.ExecutablePath)"
        $parent=Find-Server ([int]$service.ParentProcessId)
        if ($parent -and $parent.CreationDate -le $service.CreationDate) {
            Report "Parent: $($parent.Name) PID $($parent.ProcessId)"
        }
    }
    if ($owners.Count -ne 1 -or (Test-Path -LiteralPath $lock)) {
        Report 'Multiple listeners or a live lock. Close the owning application and retry.'
        return
    }
    if ($service.Name -ine 'magnitude.exe' -or !$service.ExecutablePath -or $service.CommandLine -notmatch '(?i)(?:^|\s)serve(?:\s|$)') {
        Report 'This listener is not a verified magnitude.exe serve process. Left it running.'
        return
    }
    $account=Invoke-CimMethod -InputObject $service -MethodName GetOwnerSid
    if ($account.ReturnValue -ne 0 -or $account.Sid -ne [System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value) {
        Report 'Cannot verify the process belongs to this user. Left it running.'
        return
    }
    $process=Get-Process -Id $id -ErrorAction Stop
    $null=$process.Handle
    if ($process.Path -ine $service.ExecutablePath -or [math]::Abs(($process.StartTime-$service.CreationDate).TotalSeconds) -gt 0.1) {throw 'Process changed. Left untouched.'}
    Report 'A Magnitude CLI server is listening without a FrameVision lock. Stopping it interrupts ALL clients using this server.'
    $answer=Confirm-Server STOP $id "After closing any programs using this server, type STOP $id to stop it now. Press Enter to leave it running"
    if ($answer -cne "STOP $id") {Report 'Listener left running.';return}
    if ($process.HasExited -or (Test-Path -LiteralPath $lock) -or (@(List-Owners) -notcontains $id)) {throw 'Server state changed. Retry.'}
    $process.Kill()
    if (!$process.WaitForExit(7000)) {throw 'Server has not exited.'}
    Start-Sleep -Seconds 2
    $left=@(List-Owners)
    if ($left.Count) {Report "Port reopened by PID $left. Close the application that starts Magnitude automatically."}
    else {Report 'Port 10100 is free. Try Load in BloodMotion.'}
}
function Find-Server([int]$number) {
    Get-CimInstance -ClassName Win32_Process -Filter "ProcessId=$number" -ErrorAction Stop
}
function Clear-Expired {
    if (!(Test-Path -LiteralPath $lock)) { return }
    if (Find-Server $number) { throw 'PID still exists. Keeping lock.' }
    $backup=Join-Path $logs ("bloodmotion_expired_{0}_{1}.json" -f $number,[guid]::NewGuid().ToString('N'))
    if ([IO.File]::ReadAllText($lock) -cne $raw) {throw 'Lock changed. Retry.'}
    [IO.File]::Move($lock,$backup)
    Report "Moved expired lock to $backup"
}
function Recover {
    if (!(Test-Path -LiteralPath $lock)) {Report 'No FrameVision LLM lock present.';return}
    $raw=[IO.File]::ReadAllText($lock)
    $info=ConvertFrom-Json -InputObject $raw
    $number=[int]$info.pid
    if ($info.kind -ne 'llm' -or $number -le 0) {throw 'Unknown or pending lock. Left unchanged.'}
    Report "Model $($info.model), PID $number, runner $($info.runner)"
    $server=Find-Server $number
    if (!$server) {
        Start-Sleep -Milliseconds 250
        Clear-Expired
        return
    }
    Report "Active process $($server.Name), parent PID $($server.ParentProcessId)"
    if ("$($info.bloodmotion_owner)" -notmatch '^[a-f0-9]{32}$') {
        Report 'This is not a verified BloodMotion session. Check LLM Chat or another running FrameVision tool. Left unchanged.'
        return
    }
    if ($info.runner -eq 'BloodMotion shared Magnitude client') {Report 'Click Disconnect in the connected BloodMotion window and retry.';return}
    $parent=Find-Server ([int]$server.ParentProcessId)
    if ($parent -and $parent.CreationDate -le $server.CreationDate) {
        Report "Owning application is still open ($($parent.Name)). Unload in that window or close it first."
        return
    }
    if ($info.bloodmotion_host_pid -and [int]$info.bloodmotion_host_pid -ne $server.ParentProcessId) {throw 'Host PID mismatch. Left unchanged.'}
    $when=[datetime]::Parse($info.started_at,[Globalization.CultureInfo]::InvariantCulture)
    if ([math]::Abs(($server.CreationDate-$when).TotalSeconds) -gt 10) {throw 'PID may have been reused. Left unchanged.'}
    if (!$server.ExecutablePath -or $server.ExecutablePath -ine $info.runner) {throw 'Executable identity not verified. Left unchanged.'}
    $llama=($server.Name -ieq 'llama-server.exe' -and $server.CommandLine -match '--alias\s+bloodmotion\b' -and $info.model_path -and $server.CommandLine.Contains([string]$info.model_path))
    $mag=($server.Name -ieq 'magnitude.exe' -and $server.CommandLine -match '\sserve\s*$')
    if (!$llama -and !$mag) {throw 'Server launch arguments do not match BloodMotion. Left unchanged.'}
    Report 'The original BloodMotion window is closed but its server remained running.'
    $answer=Confirm-Server UNLOAD $number "Type UNLOAD to stop only this orphaned BloodMotion server (PID $number), or Enter to leave it running"
    if ($answer -cne 'UNLOAD') {Report 'No changes made.';return}
    $process=Get-Process -Id $number -ErrorAction Stop
    $null=$process.Handle
    if ([math]::Abs(($process.StartTime-$server.CreationDate).TotalSeconds) -gt 0.1 -or $process.Path -ine $server.ExecutablePath -or [IO.File]::ReadAllText($lock) -cne $raw) {throw 'Process or lock changed. Stopped recovery.'}
    $process.Kill()
    if (!$process.WaitForExit(7000)) {throw 'Server did not exit. Keeping lock.'}
    Report 'Orphaned server exited.'
    Clear-Expired
}
Report 'Checking FrameVision sessions and Magnitude.'
 $failed=$false
try { Recover } catch {$failed=$true;Report "Recovery: $($_.Exception.Message)"}
try { Check-Port } catch {$failed=$true;Report "Port check: $($_.Exception.Message)"}
Write-Host "Report: $log"

if ($failed) {exit 1}
