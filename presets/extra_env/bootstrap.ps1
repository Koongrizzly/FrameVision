$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Resolve-Path "$PSScriptRoot\..\..").Path
$base = (Get-Location).Path
$rt = "$base\runtime\fv_groovamusic"
$envDir = "$base\environments\.groovamusic"
foreach ($folder in @('logs','presets\setsave','temp','models\groovamusic','output\audio\groovamusic','environments','runtime\fv_groovamusic')) {
    [void][IO.Directory]::CreateDirectory((Join-Path $base $folder))
}
Start-Transcript -Path "$base\logs\bootstrap_$(Get-Date -Format yyyyMMdd_HHmmss_fff).log" | Out-Null
try {
    if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -eq 'ARM64') {throw 'Windows x64 is required.'}
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $env:UV_CACHE_DIR = "$base\temp\uv-cache"
    $env:UV_PYTHON_INSTALL_DIR = "$rt\python"
    $env:UV_PYTHON_BIN_DIR = "$rt\python-bin"
    $env:UV_NO_CONFIG = '1'
    $env:UV_LINK_MODE = 'copy'
    $env:PYTHONHOME = $null
    $env:PYTHONPATH = $null
    $env:VIRTUAL_ENV = $null
    $env:PYTHONNOUSERSITE = '1'
    $env:TEMP = "$base\temp"
    $env:TMP = $env:TEMP
    $uv = "$rt\uv.exe"
    function Invoke-LocalUv {
        & $uv @args
        if ($LASTEXITCODE -ne 0) {throw "uv failed with exit code $LASTEXITCODE"}
    }
    if (-not (Test-Path -LiteralPath $uv)) {
        Write-Host 'Downloading portable uv from PyPI...'
        $metadata = Invoke-RestMethod -Uri 'https://pypi.org/pypi/uv/0.9.18/json'
        $wheel = $metadata.urls | Where-Object {$_.filename -like '*-win_amd64.whl'} | Select-Object -First 1
        if (-not $wheel) {throw 'No Windows x64 uv wheel found.'}
        $archive = "$base\temp\uv.zip"
        Invoke-WebRequest -UseBasicParsing -Uri $wheel.url -OutFile $archive
        if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $wheel.digests.sha256) {throw 'uv checksum mismatch'}
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $zip = [IO.Compression.ZipFile]::OpenRead($archive)
        try {
            $entry = $zip.Entries | Where-Object {$_.Name -eq 'uv.exe'} | Select-Object -First 1
            if (-not $entry) {throw 'Missing uv.exe in wheel.'}
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, "$uv.new", $true)
        } finally { $zip.Dispose() }
        Move-Item -LiteralPath "$uv.new" -Destination $uv
        Remove-Item -LiteralPath $archive
    }
    $py = "$envDir\Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $py)) {
        Write-Host 'Preparing private Python 3.12...'
        Invoke-LocalUv venv --managed-python --python 3.12 $envDir
    }
    Invoke-LocalUv pip install --python $py 'PySide6-Essentials==6.9.3'
    & $py -I -c "from PySide6 import QtCore, QtWidgets"
    if ($LASTEXITCODE -ne 0) { throw 'Qt failed to load. Check the Microsoft Visual C++ x64 runtime.' }
    Set-Content -LiteralPath "$rt\gui.ready" -Value 'ok'
} finally { Stop-Transcript | Out-Null }
