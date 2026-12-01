<#
.SYNOPSIS
    Phase 5 Forecast and Baseline Generation Script for Windows (PowerShell)
.DESCRIPTION
    Runs all model forecast rollouts and baseline extractions for validation (2017-2018)
    and test (2020) splits.
#>

param (
    [string]$Split = "all",
    [string]$Device = "cuda"
)

$ErrorActionPreference = "Stop"

# Activate virtual environment
if (Test-Path ".venv\Scripts\Activate.ps1") {
    & .venv\Scripts\Activate.ps1
}

New-Item -ItemType Directory -Force -Path results\forecasts | Out-Null
New-Item -ItemType Directory -Force -Path results\figures | Out-Null

function Run-Phase5-Split {
    param ([string]$CurrentSplit)

    Write-Host "=================================================================" -ForegroundColor Cyan
    Write-Host " Processing Split: $CurrentSplit (Device: $Device)" -ForegroundColor Cyan
    Write-Host "=================================================================" -ForegroundColor Cyan

    if ($CurrentSplit -eq "test") {
        $env:ALLOW_TEST = "1"
    }

    # 1. Baselines
    Write-Host "[1/5] Building all baselines for $CurrentSplit..." -ForegroundColor Yellow
    python -m src.baselines --split $CurrentSplit --baseline all --output_dir results/forecasts

    # 2. Condition C0 Forecasts
    Write-Host "[2/5] Generating C0 forecasts ($CurrentSplit)..." -ForegroundColor Yellow
    python -m src.forecast --checkpoint results/checkpoints/C0/seed0/best.pt --split $CurrentSplit --device $Device
    python -m src.forecast --checkpoint results/checkpoints/C0/seed0/best_stageA.pt --split $CurrentSplit --device $Device

    # 3. Condition C1 Forecasts
    Write-Host "[3/5] Generating C1 forecasts ($CurrentSplit)..." -ForegroundColor Yellow
    python -m src.forecast --checkpoint results/checkpoints/C1/seed0/best.pt --split $CurrentSplit --device $Device
    python -m src.forecast --checkpoint results/checkpoints/C1/seed0/best_stageA.pt --split $CurrentSplit --device $Device

    # 4. Condition C2 Forecasts
    Write-Host "[4/5] Generating C2 forecasts ($CurrentSplit)..." -ForegroundColor Yellow
    python -m src.forecast --checkpoint results/checkpoints/C2/seed0/best.pt --split $CurrentSplit --device $Device
    python -m src.forecast --checkpoint results/checkpoints/C2/seed0/best_stageA.pt --split $CurrentSplit --device $Device

    # 5. Diagnostic Spot Plot
    Write-Host "[5/5] Generating diagnostic spot plot ($CurrentSplit)..." -ForegroundColor Yellow
    python scripts/plot_forecast_check.py `
        --forecast "results/forecasts/C0_seed0_${CurrentSplit}.zarr" `
        --truth "results/forecasts/truth_${CurrentSplit}.zarr" `
        --output "results/figures/forecast_spot_check_${CurrentSplit}.png" `
        --lead_hours 72
}

if ($Split -eq "val") {
    Run-Phase5-Split -CurrentSplit "val"
} elseif ($Split -eq "test") {
    Run-Phase5-Split -CurrentSplit "test"
} elseif ($Split -eq "all") {
    Run-Phase5-Split -CurrentSplit "val"
    Run-Phase5-Split -CurrentSplit "test"
} else {
    Write-Error "Invalid split: $Split. Choose 'val', 'test', or 'all'."
}

Write-Host "=================================================================" -ForegroundColor Green
Write-Host " Phase 5 Generation Complete!" -ForegroundColor Green
Write-Host " Stores saved in results/forecasts/" -ForegroundColor Green
Write-Host " Diagnostic plots saved in results/figures/" -ForegroundColor Green
Write-Host "=================================================================" -ForegroundColor Green
