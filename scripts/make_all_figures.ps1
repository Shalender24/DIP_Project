# Generates all publication and evaluation figures across Phases 7, 8, and 9 (PowerShell)
$ErrorActionPreference = "Stop"

Write-Host "=== [1/3] Generating Phase 7 Evaluation & Diagnostic Figures ===" -ForegroundColor Cyan
python scripts/plot_phase7_figures.py --metrics_csv results/metrics/metrics_long.csv --forecast_dir results/forecasts --output_dir results/figures

Write-Host "=== [2/3] Generating Phase 8 Keisler & Baseline Overlay Figures ===" -ForegroundColor Cyan
python scripts/compare_keisler.py

Write-Host "=== [3/3] Generating Phase 9 Ablation & Robustness Figures ===" -ForegroundColor Cyan
python scripts/run_ablations.py

Write-Host "=== All Figures Generated Successfully in results/figures/ ===" -ForegroundColor Green
