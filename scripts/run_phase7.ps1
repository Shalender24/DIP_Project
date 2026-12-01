# Phase 7 Execution Script (PowerShell for Windows)
# Runs unit tests, computes test metrics, performs block bootstrap, tests hypotheses, and generates figures.

$ErrorActionPreference = "Stop"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " STARTING PHASE 7: EVALUATION & HYPOTHESIS TESTING" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

# Activate virtual environment
if (Test-Path ".venv\Scripts\Activate.ps1") {
    & .venv\Scripts\Activate.ps1
}

# Set test split allowance
$env:ALLOW_TEST = "1"

# Ensure output directories exist
New-Item -ItemType Directory -Force -Path results/metrics | Out-Null
New-Item -ItemType Directory -Force -Path results/figures | Out-Null

# 1. Run Unit Tests for verification metrics and statistical bootstrap
Write-Host "`n[Step 1/4] Running Phase 7 Unit Tests..." -ForegroundColor Yellow
pytest tests/test_metrics.py -v
if ($LASTEXITCODE -ne 0) {
    Write-Host "Tests failed! Aborting." -ForegroundColor Red
    exit 1
}

# 2. Extract IFS HRES Baseline if available
$ifs_store = "results/forecasts/ifs_test.zarr"
if (-not (Test-Path $ifs_store)) {
    Write-Host "`n[Step 2/4] Checking IFS HRES baseline on test set..." -ForegroundColor Yellow
    try {
        python -m src.baselines --split test --baseline ifs --output_dir results/forecasts
    } catch {
        Write-Host "--> IFS HRES extraction skipped (full IFS comparison is conducted in Phase 8)." -ForegroundColor DarkYellow
    }
} else {
    Write-Host "`n[Step 2/4] IFS HRES baseline store already present: $ifs_store" -ForegroundColor Green
}

# 3. Compute Metrics, Block Bootstrap CIs, and Evaluate Hypotheses
Write-Host "`n[Step 3/4] Running full test set evaluation (9 combos + baselines)..." -ForegroundColor Yellow
python -m src.evaluate --split test --seed 0 --forecast_dir results/forecasts --output_dir results/metrics
if ($LASTEXITCODE -ne 0) {
    Write-Host "Evaluation failed! Aborting." -ForegroundColor Red
    exit 1
}

# 4. Generate All 7 Publication Figures
Write-Host "`n[Step 4/4] Generating all 7 publication figures..." -ForegroundColor Yellow
python scripts/plot_phase7_figures.py --metrics_csv results/metrics/metrics_long.csv --forecast_dir results/forecasts --output_dir results/figures
if ($LASTEXITCODE -ne 0) {
    Write-Host "Figure generation failed!" -ForegroundColor Red
    exit 1
}

Write-Host "`n==========================================================" -ForegroundColor Cyan
Write-Host " PHASE 7 EXECUTION COMPLETE!" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan
