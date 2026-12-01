# Phase 6 Execution Script (PowerShell for Windows)
# Fits P1/P2 parameters on validation, freezes them, applies to test sets, and plots diagnostics.

$ErrorActionPreference = "Stop"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " STARTING PHASE 6: CLASSICAL POST-PROCESSING (P1 & P2)" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

# Ensure output directories exist
New-Item -ItemType Directory -Force -Path results/post_params | Out-Null
New-Item -ItemType Directory -Force -Path results/figures | Out-Null
New-Item -ItemType Directory -Force -Path results/forecasts | Out-Null

# 1. Run Unit Tests to ensure mathematical invariants hold
Write-Host "`n[Step 1/4] Running Phase 6 Unit Tests..." -ForegroundColor Yellow
pytest tests/test_post.py -v
if ($LASTEXITCODE -ne 0) {
    Write-Host "Tests failed! Aborting." -ForegroundColor Red
    exit 1
}

# 2. Fit P1 (Unsharp) and P2 (Wiener) on VALIDATION forecasts for each condition
$conditions = @("C0", "C1", "C2")

Write-Host "`n[Step 2/4] Fitting post-processing parameters on validation forecasts..." -ForegroundColor Yellow
foreach ($cond in $conditions) {
    $val_store = "results/forecasts/${cond}_seed0_val.zarr"
    if (Test-Path $val_store) {
        Write-Host "--> Fitting P1 & P2 for condition: $cond (seed 0)" -ForegroundColor Green
        python scripts/fit_post.py --cond $cond --seed 0
    } else {
        Write-Host "--> [Notice] Validation store $val_store not found. Skipping $cond fitting." -ForegroundColor DarkYellow
    }
}

# 3. Apply frozen P1 and P2 to TEST forecasts
Write-Host "`n[Step 3/4] Applying frozen post-processors to test forecasts (ALLOW_TEST=1)..." -ForegroundColor Yellow
$env:ALLOW_TEST = "1"

foreach ($cond in $conditions) {
    $test_store = "results/forecasts/${cond}_seed0_test.zarr"
    $p1_param = "results/post_params/p1_$($cond.ToLower())_seed0.json"
    $p2_param = "results/post_params/p2_$($cond.ToLower())_seed0.npz"

    if ((Test-Path $test_store) -and (Test-Path $p1_param) -and (Test-Path $p2_param)) {
        Write-Host "--> Applying P1 & P2 to test store: $test_store" -ForegroundColor Green
        python scripts/apply_post.py --cond $cond --seed 0 --split test
    } else {
        Write-Host "--> [Notice] Test store $test_store or param files not found. Skipping $cond application." -ForegroundColor DarkYellow
    }
}

# 4. Generate Diagnostic Verification Plots
Write-Host "`n[Step 4/4] Generating Phase 6 diagnostic plots..." -ForegroundColor Yellow
foreach ($cond in $conditions) {
    $p0_store = "results/forecasts/${cond}_seed0_test.zarr"
    $p1_store = "results/forecasts/${cond}_seed0_test_P1.zarr"
    $p2_store = "results/forecasts/${cond}_seed0_test_P2.zarr"
    $tr_store = "results/forecasts/truth_test.zarr"

    if ((Test-Path $p0_store) -and (Test-Path $p1_store) -and (Test-Path $p2_store) -and (Test-Path $tr_store)) {
        Write-Host "--> Generating spot check plot for condition: $cond" -ForegroundColor Green
        python scripts/plot_post_check.py --cond $cond --seed 0 --split test --lead-hours 72
    }
}

Write-Host "`n==========================================================" -ForegroundColor Cyan
Write-Host " PHASE 6 EXECUTION COMPLETE!" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan
