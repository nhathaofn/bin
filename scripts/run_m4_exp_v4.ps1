[CmdletBinding()]
param(
    [string[]]$Variants = @("M1", "B0", "B1", "B2"),
    [string]$Preset = "bin-base",
    [string]$Profile = "rtx3050-6gb",
    [string]$Stages = "G0-G4",
    [string]$Steps = "G0:200,G1:400,G2:600,G3:400,G4:80",
    [int]$BatchSize = 64,
    [int]$DBase = 128,
    [double]$DeltaAlphaBias = 3.9,
    [string]$SleepSchedule = "quick",
    [int]$VerN = 200,
    [int]$VerCalN = 160,
    [int]$Distractors = 1000,
    [int]$Seed = 42,
    [string]$ExpRoot = "runs\m4_exp_v4",
    [string]$TagPrefix = "m4exp_v4",
    [string]$EvalName = "eval_suite_m4_exp_v4",
    [switch]$SkipExisting,
    [switch]$EvalOnly,
    [switch]$Smoke,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$allowedVariants = @("M1", "B0", "B1", "B2")
$Variants = @(
    $Variants |
        ForEach-Object { $_ -split "," } |
        ForEach-Object { $_.Trim().ToUpperInvariant() } |
        Where-Object { $_ -ne "" }
)
if ($Variants.Count -eq 0) {
    throw "Variants cannot be empty."
}
foreach ($v in $Variants) {
    if ($allowedVariants -notcontains $v) {
        throw "Invalid variant '$v'. Allowed: $($allowedVariants -join ', ')"
    }
}

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    throw "Python venv executable not found: $PythonExe"
}

function Find-LatestBestCheckpoint {
    param(
        [string]$TrainRoot,
        [string]$Variant,
        [string]$Tag
    )
    if (-not (Test-Path $TrainRoot)) {
        return $null
    }
    $pattern = "*_${Variant}_${Tag}"
    $dirs = Get-ChildItem -Directory -Path $TrainRoot -Filter $pattern |
        Sort-Object LastWriteTime -Descending
    foreach ($dir in $dirs) {
        $bestPath = Join-Path $dir.FullName "best.pt"
        if (Test-Path $bestPath) {
            return $bestPath
        }
    }
    return $null
}

function Format-CommandPreview {
    param(
        [string]$Exe,
        [string[]]$CmdArgs
    )
    $parts = @($Exe) + ($CmdArgs | ForEach-Object {
        if ($_ -match '\s') { '"' + $_ + '"' } else { $_ }
    })
    return ($parts -join " ")
}

$prevPyUnbuffered = $env:PYTHONUNBUFFERED
$env:PYTHONUNBUFFERED = "1"
Push-Location $ProjectRoot
try {
    $resolvedExp = if ([System.IO.Path]::IsPathRooted($ExpRoot)) {
        $ExpRoot
    } else {
        Join-Path $ProjectRoot $ExpRoot
    }
    $trainRoot = Join-Path $resolvedExp "train"
    $evalRoot = Join-Path $resolvedExp "eval"
    $dbRoot = Join-Path $resolvedExp "train_dbs"
    $logRoot = Join-Path $resolvedExp "logs"
    $evalSuffix = if ($Smoke) { "_smoke" } else { "" }
    $evalOut = Join-Path $evalRoot "${EvalName}${evalSuffix}.json"
    $deltaAlphaStr = $DeltaAlphaBias.ToString([System.Globalization.CultureInfo]::InvariantCulture)

    if (-not $DryRun) {
        New-Item -ItemType Directory -Force -Path $trainRoot, $evalRoot, $dbRoot, $logRoot | Out-Null
    }

    $ckptArgs = @()
    foreach ($var in $Variants) {
        $tag = "${TagPrefix}_${var}_mup"
        $existingBest = Find-LatestBestCheckpoint -TrainRoot $trainRoot -Variant $var -Tag $tag

        if ($EvalOnly) {
            if (-not $existingBest) {
                throw "EvalOnly specified, but no best.pt found for variant $var under $trainRoot (tag $tag)."
            }
            Write-Host "[EVAL-ONLY] $var -> $existingBest"
            $ckptArgs += @("--checkpoint", "${var}=${existingBest}")
            continue
        }

        if ($SkipExisting -and $existingBest) {
            Write-Host "[SKIP] $var already has checkpoint: $existingBest"
            $ckptArgs += @("--checkpoint", "${var}=${existingBest}")
            continue
        }

        $varDb = Join-Path $dbRoot $var
        $trainArgs = @(
            "-u",
            "scripts\train_curriculum.py",
            "--preset", $Preset,
            "--variant", $var,
            "--profile", $Profile,
            "--use-mup",
            "--d-base", "$DBase",
            "--delta-alpha-bias", $deltaAlphaStr,
            "--stages", $Stages,
            "--steps", $Steps,
            "--batch-size", "$BatchSize",
            "--sleep-schedule", $SleepSchedule,
            "--ver-n", "$VerN",
            "--ver-cal-n", "$VerCalN",
            "--distractors", "0",
            "--seed", "$Seed",
            "--db-dir", $varDb,
            "--runs-dir", $trainRoot,
            "--tag", $tag
        )
        if ($Smoke) {
            $trainArgs += "--smoke"
        }

        Write-Host ""
        Write-Host ("=== [TRAIN] {0} ({1}, {2}) ===" -f $var, $Preset, $Steps)
        Write-Host (Format-CommandPreview -Exe $PythonExe -CmdArgs $trainArgs)

        if ($DryRun) {
            $ckptArgs += @("--checkpoint", "${var}=<latest_${tag}>\best.pt")
            continue
        }

        if (Test-Path $varDb) {
            Remove-Item -Recurse -Force $varDb
        }
        New-Item -ItemType Directory -Force -Path $varDb | Out-Null

        $ts = Get-Date -Format "yyyyMMdd_HHmmss"
        $logFile = Join-Path $logRoot "${ts}_train_${var}.log"
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            & $PythonExe @trainArgs 2>&1 | Tee-Object -FilePath $logFile
            $code = $LASTEXITCODE
        }
        finally {
            $ErrorActionPreference = $prevEap
        }
        if ($code -ne 0) {
            Write-Error "Training failed for variant $var with exit code $code. Log: $logFile"
            exit $code
        }

        $bestPath = Find-LatestBestCheckpoint -TrainRoot $trainRoot -Variant $var -Tag $tag
        if (-not $bestPath) {
            throw "Training finished for variant $var, but best.pt was not found under $trainRoot (tag $tag)."
        }
        Write-Host "[OK] $var best checkpoint: $bestPath"
        $ckptArgs += @("--checkpoint", "${var}=${bestPath}")
    }

    $variantsCsv = $Variants -join ","
    $evalArgs = @(
        "-u",
        "scripts\eval_suite.py",
        "--preset", $Preset,
        "--profile", $Profile,
        "--variants", $variantsCsv
    ) + $ckptArgs + @(
        "--seed", "$Seed",
        "--json-out", $evalOut
    )
    if ($Smoke) {
        $evalArgs += "--smoke"
    } else {
        $evalArgs += @("--distractors", "$Distractors")
    }

    Write-Host ""
    Write-Host ("=== [EVAL] {0} -> {1} ===" -f $variantsCsv, $evalOut)
    Write-Host (Format-CommandPreview -Exe $PythonExe -CmdArgs $evalArgs)

    if (-not $DryRun) {
        $ts = Get-Date -Format "yyyyMMdd_HHmmss"
        $evalLog = Join-Path $logRoot "${ts}_eval.log"
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            & $PythonExe @evalArgs 2>&1 | Tee-Object -FilePath $evalLog
            $code = $LASTEXITCODE
        }
        finally {
            $ErrorActionPreference = $prevEap
        }
        if ($code -ne 0) {
            Write-Error "Evaluation failed with exit code $code. Log: $evalLog"
            exit $code
        }
        Write-Host ""
        Write-Host "[DONE] Eval JSON written to: $evalOut"
    }
}
finally {
    if ($null -eq $prevPyUnbuffered) {
        Remove-Item Env:PYTHONUNBUFFERED -ErrorAction SilentlyContinue
    } else {
        $env:PYTHONUNBUFFERED = $prevPyUnbuffered
    }
    Pop-Location
}
