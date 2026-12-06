param(
    [Alias("BootstrapOnly")][switch]$FVDownloadBootstrapOnly,
    [Alias("Url")][string]$FVDownloadUrl,
    [Alias("Destination")][string]$FVDownloadDestination,
    [Alias("AppRoot")][string]$FVDownloadAppRoot = $env:FV_INSTALL_ROOT
)

function Invoke-FVWindowsDownload {
    param([string]$Source, [string]$Target)
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $oldProgress = $ProgressPreference
    try {
        $ProgressPreference = 'SilentlyContinue'
        Invoke-WebRequest -UseBasicParsing -Uri $Source -OutFile $Target -ErrorAction Stop
        if (!(Test-Path -LiteralPath $Target -PathType Leaf) -or (Get-Item -LiteralPath $Target).Length -eq 0) { throw 'Empty or missing download.' }
    } finally { $ProgressPreference = $oldProgress }
}

function Install-FVAria2 {
    param([string]$Root)
    $bin = Join-Path $Root 'presets\bin'
    $exe = Join-Path $bin 'aria2c.exe'
    if (Test-Path -LiteralPath $exe -PathType Leaf) { return }
    New-Item -ItemType Directory -Path $bin -Force -ErrorAction Stop | Out-Null
    $tmp = Join-Path $env:TEMP ('fv_aria2_' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $tmp -ErrorAction Stop | Out-Null
    try {
        $zip = Join-Path $tmp 'aria2.zip'
        Write-Host 'Installing portable aria2c 1.37.0 (Windows x64)...'
        Invoke-FVWindowsDownload 'https://github.com/aria2/aria2/releases/download/release-1.37.0/aria2-1.37.0-win-64bit-build1.zip' $zip
        $expected = '67D015301EEF0B612191212D564C5BB0A14B5B9C4796B76454276A4D28D9B288'
        if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256 -ErrorAction Stop).Hash -ne $expected) { throw 'aria2 archive SHA-256 mismatch.' }
        Expand-Archive -LiteralPath $zip -DestinationPath $tmp -Force -ErrorAction Stop
        $source = Get-ChildItem -LiteralPath $tmp -Recurse -File -Filter 'aria2c.exe' | Select-Object -First 1
        if (!$source) { throw 'aria2c.exe missing from archive.' }
        Copy-Item -LiteralPath $source.FullName -Destination $exe -Force -ErrorAction Stop
        try {
            & $exe --no-conf=true --version | Out-Null
            if ($LASTEXITCODE -ne 0) { throw 'aria2c version check failed.' }
        } catch { Remove-Item -LiteralPath $exe -Force -ErrorAction SilentlyContinue; throw }
        Write-Host 'aria2c.exe: OK'
    } finally { Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue }
}

function Get-FVInstallerFile {
    param([string]$Source, [string]$Target, [string]$Root)
    if (!$Source -or !$Target -or !$Root) { throw 'Download URL, destination and app root are required.' }
    $Target = [IO.Path]::GetFullPath($Target)
    $dir = [IO.Path]::GetDirectoryName($Target)
    New-Item -ItemType Directory -Path $dir -Force -ErrorAction Stop | Out-Null
    $partial = $Target + '.fvpart'
    $exe = Join-Path $Root 'presets\bin\aria2c.exe'
    try {
        if (Test-Path -LiteralPath $exe -PathType Leaf) {
            Write-Host ('Downloading with aria2c: ' + [IO.Path]::GetFileName($Target))
            try {
                & $exe --no-conf=true --check-certificate=true --continue=true --allow-overwrite=true --auto-file-renaming=false --max-connection-per-server=8 --split=8 --min-split-size=4M --max-tries=3 --retry-wait=3 --connect-timeout=20 --timeout=60 --file-allocation=none "--dir=$dir" "--out=$([IO.Path]::GetFileName($partial))" -- $Source
                if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath $partial -PathType Leaf) -or (Get-Item -LiteralPath $partial).Length -eq 0) { throw 'aria2c download failed.' }
                Move-Item -LiteralPath $partial -Destination $Target -Force -ErrorAction Stop
                return
            } catch { Write-Warning ('aria2c failed; using Windows download fallback: ' + $_.Exception.Message) }
        }
        Remove-Item -LiteralPath $partial, ($partial + '.aria2') -Force -ErrorAction SilentlyContinue
        Write-Host ('Downloading with Windows fallback: ' + [IO.Path]::GetFileName($Target))
        Invoke-FVWindowsDownload $Source $partial
        Move-Item -LiteralPath $partial -Destination $Target -Force -ErrorAction Stop
    } finally { Remove-Item -LiteralPath $partial, ($partial + '.aria2') -Force -ErrorAction SilentlyContinue }
}

# Dot-sourcing from the batch file must define functions only, never exit its host.
if ($MyInvocation.InvocationName -ne '.') {
    $ErrorActionPreference = 'Stop'
    try {
        if (!$FVDownloadAppRoot) { $FVDownloadAppRoot = Join-Path $PSScriptRoot '..\..' }
        if ($FVDownloadBootstrapOnly) { Install-FVAria2 $FVDownloadAppRoot }
        else { Get-FVInstallerFile $FVDownloadUrl $FVDownloadDestination $FVDownloadAppRoot }
        exit 0
    } catch { [Console]::Error.WriteLine($_.Exception.Message); exit 1 }
}
