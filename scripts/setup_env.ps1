[CmdletBinding()]
param(
    [string]$ProjectRoot = "",
    [string]$CacheRoot = "",
    [string]$CudaIndex = "auto",
    [string]$PythonSpec = "",
    [double]$MinFreeGB = -1.0,
    [string]$Extras = "dev",
    [string]$TorchIndexBase = "https://download.pytorch.org/whl",
    [switch]$PersistUserEnv,
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($ProjectRoot)) {
    $ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
} else {
    $ProjectRoot = [System.IO.Path]::GetFullPath($ProjectRoot)
}

# Lightweight bootstrap YAML reader for configs/paths.yaml + configs/paths.local.yaml
# (runs before Python/PyYAML exists in .venv).
function Read-PathsYamlFile([string]$FilePath, [hashtable]$Acc) {
    if (-not (Test-Path $FilePath)) { return }
    $section = ""
    $inListKey = ""
    foreach ($line in (Get-Content -Path $FilePath -Encoding UTF8)) {
        if ($line -match '^\s*#' -or $line -match '^\s*$') { continue }
        if ($line -match '^([A-Za-z0-9_]+)\s*:\s*(.*)$') {
            $k = $Matches[1]
            $v = ($Matches[2] -replace '\s+#.*$', '').Trim().Trim('"', "'")
            $inListKey = ""
            if ([string]::IsNullOrEmpty($v)) {
                $section = $k
                if (-not $Acc.ContainsKey($section)) { $Acc[$section] = @{} }
            } else {
                $section = ""
                $Acc[$k] = ($v -replace '\\\\', '\')
            }
            continue
        }
        if ($section -and $line -match '^\s{2}([A-Za-z0-9_]+)\s*:\s*(.*)$') {
            $k = $Matches[1]
            $v = ($Matches[2] -replace '\s+#.*$', '').Trim().Trim('"', "'")
            if ([string]::IsNullOrEmpty($v)) {
                $inListKey = $k
                $Acc[$section][$k] = @()
            } else {
                $inListKey = ""
                if ($v -ne "null") {
                    $Acc[$section][$k] = ($v -replace '\\\\', '\')
                } else {
                    $Acc[$section][$k] = $null
                }
            }
            continue
        }
        if ($section -and $inListKey -and $line -match '^\s+-\s*(.+)$') {
            $item = ($Matches[1] -replace '\s+#.*$', '').Trim().Trim('"', "'")
            $Acc[$section][$inListKey] += $item
        }
    }
}

function Resolve-UnderRoot([string]$RawPath, [string]$RootDir) {
    if (-not [System.IO.Path]::IsPathRooted($RawPath)) {
        return [System.IO.Path]::GetFullPath((Join-Path $RootDir $RawPath))
    }
    return [System.IO.Path]::GetFullPath($RawPath)
}

function Read-DefaultPythonSpec([string]$RootDir) {
    $pyproject = Join-Path $RootDir "pyproject.toml"
    if (Test-Path $pyproject) {
        $text = Get-Content -Path $pyproject -Raw -Encoding UTF8
        if ($text -match 'requires-python\s*=\s*"[^"]*<(\d+)\.(\d+)') {
            $maj = [int]$Matches[1]
            $min = [int]$Matches[2] - 1
            if ($min -ge 0) { return "$maj.$min" }
        }
        if ($text -match 'requires-python\s*=\s*"[^"]*>=(\d+\.\d+)') {
            return $Matches[1]
        }
    }
    return "3.13"
}

function Find-MsvcCl {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $instPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null | Select-Object -First 1
        if ($instPath -and (Test-Path $instPath)) {
            $found = Get-ChildItem -Path (Join-Path $instPath "VC\Tools\MSVC") -Filter "cl.exe" -Recurse -ErrorAction SilentlyContinue |
                Where-Object { $_.FullName -match "Hostx64\\x64\\cl\.exe$" } |
                Sort-Object FullName -Descending |
                Select-Object -First 1 -ExpandProperty FullName
            if ($found) { return $found }
        }
    }
    $fallbackRoots = @(
        (Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio"),
        (Join-Path $env:ProgramFiles "Microsoft Visual Studio")
    ) | Where-Object { Test-Path $_ }
    if ($fallbackRoots.Count -gt 0) {
        return Get-ChildItem -Path $fallbackRoots -Filter "cl.exe" -Recurse -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -match "Hostx64\\x64\\cl\.exe$" } |
            Sort-Object FullName -Descending |
            Select-Object -First 1 -ExpandProperty FullName
    }
    return $null
}

function Get-DriverMaxCudaVersion {
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if (-not $smi) { return $null }
    try {
        $out = (& $smi.Source 2>$null) -join "`n"
        if ($out -match 'CUDA Version:\s*(\d+)\.(\d+)') {
            return [version]::new([int]$Matches[1], [int]$Matches[2])
        }
    } catch {
        return $null
    }
    return $null
}

function Parse-CudaIndexVersion([string]$Tag) {
    if ($Tag -match '^cu(\d{2})(\d+)$') {
        return [version]::new([int]$Matches[1], [int]$Matches[2])
    }
    return $null
}

function Get-DriveLetterFromPath([string]$PathStr) {
    return ([System.IO.Path]::GetPathRoot($PathStr)).Substring(0, 1).ToUpperInvariant()
}

function Get-DriveFreeGB([string]$DriveLetter) {
    $drv = Get-PSDrive -Name $DriveLetter -PSProvider FileSystem -ErrorAction Stop
    return [math]::Round($drv.Free / 1GB, 2)
}

# Load merged paths.yaml + paths.local.yaml
$pathsCfg = @{}
Read-PathsYamlFile (Join-Path $ProjectRoot "configs\paths.yaml") $pathsCfg
Read-PathsYamlFile (Join-Path $ProjectRoot "configs\paths.local.yaml") $pathsCfg

$venvRel = if ($pathsCfg.ContainsKey("venv_dir") -and $pathsCfg["venv_dir"]) { $pathsCfg["venv_dir"] } else { ".venv" }
$venvDir = Resolve-UnderRoot $venvRel $ProjectRoot
$venvPython = Join-Path $venvDir "Scripts\python.exe"

if ([string]::IsNullOrWhiteSpace($CacheRoot)) {
    if ($pathsCfg.ContainsKey("cache") -and $pathsCfg["cache"]["root"]) {
        $CacheRoot = $pathsCfg["cache"]["root"]
    } elseif (-not [string]::IsNullOrWhiteSpace($env:UV_CACHE_DIR)) {
        $CacheRoot = Split-Path -Parent $env:UV_CACHE_DIR
    } else {
        $CacheRoot = ".cache"
    }
}
$CacheRoot = Resolve-UnderRoot $CacheRoot $ProjectRoot

$cacheSubdirs = if ($pathsCfg.ContainsKey("cache") -and $pathsCfg["cache"]["subdirs"] -and $pathsCfg["cache"]["subdirs"].Count -gt 0) {
    @($pathsCfg["cache"]["subdirs"])
} else {
    @("uv", "uv_python", "uv_tools", "pip", "torch", "tmp")
}

if ($MinFreeGB -lt 0) {
    if ($pathsCfg.ContainsKey("guards") -and $null -ne $pathsCfg["guards"]["min_free_gb"]) {
        $MinFreeGB = [double]$pathsCfg["guards"]["min_free_gb"]
    } else {
        $MinFreeGB = 15.0
    }
}
$recPagefileGB = if ($pathsCfg.ContainsKey("guards") -and $null -ne $pathsCfg["guards"]["min_recommended_pagefile_gb"]) {
    [double]$pathsCfg["guards"]["min_recommended_pagefile_gb"]
} else {
    24.0
}

if ([string]::IsNullOrWhiteSpace($PythonSpec)) {
    $PythonSpec = Read-DefaultPythonSpec $ProjectRoot
}

$reqDrive = if ($pathsCfg.ContainsKey("guards") -and -not [string]::IsNullOrWhiteSpace([string]$pathsCfg["guards"]["require_drive"])) {
    ([string]$pathsCfg["guards"]["require_drive"]).Trim().TrimEnd(":").ToUpperInvariant()
} else {
    $null
}

$projDrive = Get-DriveLetterFromPath $ProjectRoot
$venvDrive = Get-DriveLetterFromPath $venvDir
$cacheDrive = Get-DriveLetterFromPath $CacheRoot
if ($reqDrive) {
    foreach ($pair in @(
        @{ Label = "ProjectRoot"; Path = $ProjectRoot; Drive = $projDrive },
        @{ Label = "VenvDir";     Path = $venvDir;     Drive = $venvDrive },
        @{ Label = "CacheRoot";   Path = $CacheRoot;   Drive = $cacheDrive }
    )) {
        if ($pair.Drive -ne $reqDrive) {
            throw "$($pair.Label) ($($pair.Path)) is on drive $($pair.Drive):, expected require_drive=${reqDrive}:."
        }
    }
}
$trackedDrives = @("C", $projDrive, $venvDrive, $cacheDrive) | Select-Object -Unique

Write-Host "=== [bin] Pre-flight check ===" -ForegroundColor Cyan
Write-Host ("ProjectRoot  : {0} (drive {1}:)" -f $ProjectRoot, $projDrive)
Write-Host ("VenvDir      : {0}" -f $venvDir)
Write-Host ("CacheRoot    : {0} (drive {1}:)" -f $CacheRoot, $cacheDrive)
Write-Host ("PythonSpec   : {0} | MinFreeGB = {1}" -f $PythonSpec, $MinFreeGB)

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
    if ($freeBefore.ContainsKey("C") -and $freeBefore["C"] -lt ($recPagefileGB + $MinFreeGB) -and $cacheDrive -ne "C" -and (($mm.ExistingPageFiles -join "; ") -match "C:\\pagefile\.sys")) {
        Write-Warning "C: is tight ($($freeBefore['C']) GB free) while active pagefile is on C:\. Consider moving pagefile to ${cacheDrive}:\ (${recPagefileGB}+ GB) and rebooting."
    }
}

$vsCl = Find-MsvcCl
Write-Host ("MSVC x64 cl.exe = {0}" -f $(if ($vsCl) { $vsCl } else { "not found (optional for Python prototype)" }))

# Resolve per-subdir cache paths (honoring explicit cache.<subdir> overrides like src/config.py)
$cacheMap = @{}
foreach ($sub in $cacheSubdirs) {
    if ($pathsCfg.ContainsKey("cache") -and $pathsCfg["cache"].ContainsKey($sub) -and -not [string]::IsNullOrWhiteSpace([string]$pathsCfg["cache"][$sub])) {
        $cacheMap[$sub] = Resolve-UnderRoot ([string]$pathsCfg["cache"][$sub]) $ProjectRoot
    } else {
        $cacheMap[$sub] = Join-Path $CacheRoot $sub
    }
    if ($reqDrive) {
        $subDrive = Get-DriveLetterFromPath $cacheMap[$sub]
        if ($subDrive -ne $reqDrive) {
            throw "cache.$sub ($($cacheMap[$sub])) is on drive ${subDrive}:, expected require_drive=${reqDrive}:."
        }
    }
}

# Ensure cache & storage directory tree exists (derived directly from configs/paths.yaml)
$dirs = @($CacheRoot)
foreach ($sub in $cacheSubdirs) {
    $dirs += $cacheMap[$sub]
}
if ($pathsCfg.ContainsKey("storage")) {
    foreach ($entry in $pathsCfg["storage"].GetEnumerator()) {
        $resolved = Resolve-UnderRoot ([string]$entry.Value) $ProjectRoot
        if ($reqDrive) {
            $stDrive = Get-DriveLetterFromPath $resolved
            if ($stDrive -ne $reqDrive) {
                throw "storage.$($entry.Key) ($resolved) is on drive ${stDrive}:, expected require_drive=${reqDrive}:."
            }
        }
        if ($entry.Key -match '_db$' -or $resolved -match '\.(db|sqlite|sqlite3)$') {
            $dirs += (Split-Path -Parent $resolved)
        } else {
            $dirs += $resolved
        }
    }
}
foreach ($d in ($dirs | Select-Object -Unique)) {
    if ($d -and -not (Test-Path $d)) {
        New-Item -ItemType Directory -Path $d -Force | Out-Null
    }
}

# Map cache subdirs -> environment variables (no HF_HOME since bin is strictly blank-slate)
$subdirToEnv = @{
    "uv"        = "UV_CACHE_DIR"
    "uv_python" = "UV_PYTHON_INSTALL_DIR"
    "uv_tools"  = "UV_TOOL_DIR"
    "pip"       = "PIP_CACHE_DIR"
    "torch"     = "TORCH_HOME"
}
foreach ($sub in $cacheSubdirs) {
    if ($subdirToEnv.ContainsKey($sub)) {
        $envName = $subdirToEnv[$sub]
        $target = $cacheMap[$sub]
        [Environment]::SetEnvironmentVariable($envName, $target, "Process")
        if ($PersistUserEnv) {
            [Environment]::SetEnvironmentVariable($envName, $target, "User")
        }
    }
}
$tmpCache = if ($cacheMap.ContainsKey("tmp")) { $cacheMap["tmp"] } else { Join-Path $CacheRoot "tmp" }
[Environment]::SetEnvironmentVariable("TEMP", $tmpCache, "Process")
[Environment]::SetEnvironmentVariable("TMP", $tmpCache, "Process")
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

if (-not (Test-Path $venvPython)) {
    Write-Host "Creating virtual environment at $venvDir (Python $PythonSpec)..." -ForegroundColor Cyan
    & uv venv $venvDir --python $PythonSpec
    if ($LASTEXITCODE -ne 0) {
        throw "uv venv failed with exit code $LASTEXITCODE"
    }
} else {
    Write-Host "Existing virtual environment detected at $venvDir."
}

# Newest compatible CUDA index first, dynamically filtered by nvidia-smi driver cap
$candidateIndices = if ($CudaIndex -eq "auto") {
    $all = @("cu130", "cu128", "cu126", "cu124")
    $maxCuda = Get-DriverMaxCudaVersion
    if ($null -ne $maxCuda) {
        Write-Host ("NVIDIA driver max CUDA version: {0}" -f $maxCuda)
        $compat = @($all | Where-Object {
            $ver = Parse-CudaIndexVersion $_
            $null -ne $ver -and $ver -le $maxCuda
        })
        if ($compat.Count -eq 0) {
            throw "NVIDIA driver supports up to CUDA $maxCuda, older than all candidate wheels ($($all -join ', ')). Update driver or pass -CudaIndex cpu."
        }
        $compat
    } else {
        Write-Warning "Could not detect NVIDIA driver max CUDA version via nvidia-smi; trying order: $($all -join ', ')"
        $all
    }
} else {
    @($CudaIndex)
}

$installedTorch = $false
$baseUrl = $TorchIndexBase.TrimEnd("/")
foreach ($idx in $candidateIndices) {
    $url = "$baseUrl/$idx"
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

# Single source of truth: install project & optional extras directly from pyproject.toml
$editableSpec = if ([string]::IsNullOrWhiteSpace($Extras)) { $ProjectRoot } else { "${ProjectRoot}[${Extras}]" }
Write-Host "Installing bin package & dependencies from pyproject.toml ($editableSpec)..." -ForegroundColor Cyan
& uv pip install --python $venvPython "setuptools>=75.0"
if ($LASTEXITCODE -ne 0) {
    throw "Failed installing build backend setuptools (exit $LASTEXITCODE)"
}
& uv pip install --python $venvPython --no-build-isolation -e $editableSpec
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
