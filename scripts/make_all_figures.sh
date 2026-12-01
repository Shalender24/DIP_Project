#!/usr/bin/env bash
# Generates all publication and evaluation figures across Phases 7, 8, and 9.
set -e

echo "=== [1/3] Generating Phase 7 Evaluation & Diagnostic Figures ==="
python scripts/plot_phase7_figures.py --metrics_csv results/metrics/metrics_long.csv --forecast_dir results/forecasts --output_dir results/figures

echo "=== [2/3] Generating Phase 8 Keisler & Baseline Overlay Figures ==="
python scripts/compare_keisler.py

echo "=== [3/3] Generating Phase 9 Ablation & Robustness Figures ==="
python scripts/run_ablations.py

echo "=== All Figures Generated Successfully in results/figures/ ==="
