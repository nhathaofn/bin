[CmdletBinding()]
param(
    [string]$ProjectRoot = "",
    [string]$CacheRoot = "",
    [string]$CudaIndex = "auto",
    [string]$PythonSpec = "3.13",
    [double]$MinFreeGB = 15.0,
    [switch]$PersistUserEnv,
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($ProjectRoot)) {
    $ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
} else {
    $ProjectRoot = [System.IO.Path]::GetFullPath($ProjectRoot)
}

function Read-LocalCacheRoot([string]$RootDir) {
    $localCfg = Join-Path $RootDir "configs\paths.local.yaml"
    if (-not (Test-Path $localCfg)) { return "" }
    $inCache = $false
    foreach ($line in (Get-Content -Path $localCfg -Encoding UTF8)) {
        if ($line -match '^\s*#' -or $line -match '^\s*$') { continue }
        if ($line -match '^cache\s*:') { $inCache = $true; continue }
        if ($line -match '^\S') { $inCache = $false; continue }
        if ($inCache -and $line -match '^\s+root\s*:\s*["'']?([^"''#]+?)["'']?\s*$') {
            return ($Matches[1].Trim() -replace '\\\\', '\')
        }
    }
    return ""
}

if ([string]::IsNullOrWhiteSpace($CacheRoot)) {
    $localCache = Read-LocalCacheRoot $ProjectRoot
    if (-not [string]::IsNullOrWhiteSpace($localCache)) {
        $CacheRoot = $localCache
    } elseif (-not [string]::IsNullOrWhiteSpace($env:UV_CACHE_DIR)) {
        $CacheRoot = Split-Path -Parent $env:UV_CACHE_DIR
    } else {
        $CacheRoot = Join-Path $ProjectRoot ".cache"
    }
}
if (-not [System.IO.Path]::IsPathRooted($CacheRoot)) {
    $CacheRoot = Join-Path $ProjectRoot $CacheRoot
}
$CacheRoot = [System.IO.Path]::GetFullPath($CacheRoot)

function Get-DriveLetterFromPath([string]$PathStr) {
    return ([System.IO.Path]::GetPathRoot($PathStr)).Substring(0, 1).ToUpperInvariant()
}

function Get-DriveFreeGB([string]$DriveLetter) {
    $drv = Get-PSDrive -Name $DriveLetter -PSProvider FileSystem -ErrorAction Stop
    return [math]::Round($drv.Free / 1GB, 2)
}

$projDrive = Get-DriveLetterFromPath $ProjectRoot
$cacheDrive = Get-DriveLetterFromPath $CacheRoot
$trackedDrives = @("C", $projDrive, $cacheDrive) | Select-Object -Unique

Write-Host "=== [M0] Pre-flight check ===" -ForegroundColor Cyan
Write-Host ("ProjectRoot  : {0} (drive {1}:)" -f $ProjectRoot, $projDrive)
Write-Host ("CacheRoot    : {0} (drive {1}:)" -f $CacheRoot, $cacheDrive)

$freeBefore = @{}
foreach ($dl in $trackedDrives) {
    if (Get-PSDrive -Name $dl -PSProvider FileSystem -ErrorAction SilentlyContinue) {
        $freeBefore[$dl] = Get-DriveFreeGB $dl
        Write-Host ("Drive {0}: free = {1} GB" -f $dl, $freeBefore[$dl])
    }
}

foreach ($dl in @($projDrive, $cacheDrive) | Select-Object -Unique) {
    if ($freeBefore[$dl] -lt $MinFreeGB) {
        throw "Drive ${dl}: has less than $MinFreeGB GB free ($($freeBefore[$dl]) GB). Aborting."
    }
}

$lp = Get-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -ErrorAction SilentlyContinue
Write-Host ("LongPathsEnabled = {0}" -f $(if ($lp) { $lp.LongPathsEnabled } else { "unavailable" }))

$mm = Get-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management" -Name "PagingFiles","ExistingPageFiles" -ErrorAction SilentlyContinue
if ($mm) {
    Write-Host ("PagingFiles = {0} | Existing = {1}" -f ($mm.PagingFiles -join "; "), ($mm.ExistingPageFiles -join "; "))
    if ($freeBefore.ContainsKey("C") -and $freeBefore["C"] -lt 40 -and $cacheDrive -ne "C" -and (($mm.ExistingPageFiles -join "; ") -match "C:\\pagefile\.sys")) {
        Write-Warning "C: is tight ($($freeBefore['C']) GB free) while active pagefile is on C:\. Consider moving pagefile to ${cacheDrive}:\ (32-64 GB) and rebooting."
    }
}

$vsCl = Get-ChildItem -Path "C:\Program Files (x86)\Microsoft Visual Studio\2022","C:\Program Files\Microsoft Visual Studio\2022" -Filter "cl.exe" -Recurse -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -match "Hostx64\\x64\\cl\.exe$" } |
    Select-Object -First 1 -ExpandProperty FullName
Write-Host ("MSVC x64 cl.exe = {0}" -f $(if ($vsCl) { $vsCl } else { "not found (optional for Python prototype)" }))

# Ensure directory tree exists
$dirs = @(
    $CacheRoot,
    (Join-Path $CacheRoot "uv"),
    (Join-Path $CacheRoot "uv_python"),
    (Join-Path $CacheRoot "uv_tools"),
    (Join-Path $CacheRoot "pip"),
    (Join-Path $CacheRoot "torch"),
    (Join-Path $CacheRoot "huggingface"),
    (Join-Path $CacheRoot "tmp"),
    (Join-Path $ProjectRoot "data"),
    (Join-Path $ProjectRoot "data\seed"),
    (Join-Path $ProjectRoot "checkpoints"),
    (Join-Path $ProjectRoot "logs"),
    (Join-Path $ProjectRoot "docs"),
    (Join-Path $ProjectRoot "tests")
)
foreach ($d in $dirs) {
    if (-not (Test-Path $d)) {
        New-Item -ItemType Directory -Path $d -Force | Out-Null
    }
}

# Redirect cache & temp paths for this process (and optionally persist at User scope)
$envMap = @{
    "UV_CACHE_DIR"          = (Join-Path $CacheRoot "uv")
    "UV_PYTHON_INSTALL_DIR" = (Join-Path $CacheRoot "uv_python")
    "UV_TOOL_DIR"           = (Join-Path $CacheRoot "uv_tools")
    "PIP_CACHE_DIR"         = (Join-Path $CacheRoot "pip")
    "TORCH_HOME"            = (Join-Path $CacheRoot "torch")
    "HF_HOME"               = (Join-Path $CacheRoot "huggingface")
    "TEMP"                  = (Join-Path $CacheRoot "tmp")
    "TMP"                   = (Join-Path $CacheRoot "tmp")
}
foreach ($k in $envMap.Keys) {
    [Environment]::SetEnvironmentVariable($k, $envMap[$k], "Process")
    if ($PersistUserEnv -and $k -notin @("TEMP", "TMP")) {
        [Environment]::SetEnvironmentVariable($k, $envMap[$k], "User")
    }
}
Write-Host "Cache & TEMP redirected to $CacheRoot (PersistUserEnv=$PersistUserEnv)." -ForegroundColor Green

if ($SkipInstall) {
    Write-Host "SkipInstall set; exiting after pre-flight and directory setup."
    exit 0
}

$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uvCmd) {
    throw "uv is not found in PATH. Install uv from https://docs.astral.sh/uv/ first."
}
Write-Host ("Using uv: {0}" -f $uvCmd.Source)

$venvDir = Join-Path $ProjectRoot ".venv"
$venvPython = Join-Path $venvDir "Scripts\python.exe"

if (-not (Test-Path $venvPython)) {
    Write-Host "Creating virtual environment at $venvDir (Python $PythonSpec)..." -ForegroundColor Cyan
    & uv venv $venvDir --python $PythonSpec
    if ($LASTEXITCODE -ne 0) {
        throw "uv venv failed with exit code $LASTEXITCODE"
    }
} else {
    Write-Host "Existing virtual environment detected at $venvDir."
}

$candidateIndices = if ($CudaIndex -eq "auto") {
    @("cu128", "cu126", "cu130", "cu124")
} else {
    @($CudaIndex)
}

$installedTorch = $false
foreach ($idx in $candidateIndices) {
    $url = "https://download.pytorch.org/whl/$idx"
    Write-Host "Attempting PyTorch install from $url ..." -ForegroundColor Cyan
    & uv pip install --python $venvPython --index-url $url torch
    if ($LASTEXITCODE -eq 0) {
        $installedTorch = $true
        Write-Host "Installed PyTorch from $url." -ForegroundColor Green
        break
    }
    Write-Warning "Install from $url failed (exit $LASTEXITCODE), trying next index..."
}

if (-not $installedTorch) {
    throw "Failed to install PyTorch wheel from candidates: $($candidateIndices -join ', ')"
}

Write-Host "Installing base project dependencies (numpy, pyyaml, pytest) and editable package..." -ForegroundColor Cyan
& uv pip install --python $venvPython "numpy>=2.0" "pyyaml>=6.0" "pytest>=8.0" "setuptools>=75.0"
if ($LASTEXITCODE -ne 0) {
    throw "Failed installing base dependencies (exit $LASTEXITCODE)"
}

& uv pip install --python $venvPython --no-deps --no-build-isolation -e $ProjectRoot
if ($LASTEXITCODE -ne 0) {
    throw "Editable install failed (exit $LASTEXITCODE)"
}

Write-Host "Running environment verification script..." -ForegroundColor Cyan
$checkArgs = @((Join-Path $ProjectRoot "scripts\check_env.py"))
if ($CudaIndex -eq "cpu") {
    $checkArgs += "--allow-cpu"
}
& $venvPython @checkArgs
if ($LASTEXITCODE -ne 0) {
    throw "check_env.py failed with exit code $LASTEXITCODE"
}

$deltaParts = @()
foreach ($dl in $trackedDrives) {
    if ($freeBefore.ContainsKey($dl)) {
        $after = Get-DriveFreeGB $dl
        $diff = $after - $freeBefore[$dl]
        $deltaParts += ("{0}: {1} -> {2} GB ({3:+0.00;-0.00;0.00} GB)" -f $dl, $freeBefore[$dl], $after, $diff)
    }
}
Write-Host ("=== Disk delta === " + ($deltaParts -join " | ")) -ForegroundColor Cyan
