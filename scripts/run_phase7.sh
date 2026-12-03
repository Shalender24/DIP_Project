#!/usr/bin/env bash
set -e

echo "=========================================================="
echo " STARTING PHASE 7: EVALUATION & HYPOTHESIS TESTING"
echo "=========================================================="

export ALLOW_TEST=1

mkdir -p results/metrics results/figures

# 1. Run Unit Tests
echo -e "\n[Step 1/4] Running Phase 7 Unit Tests..."
pytest tests/test_metrics.py -v

# 2. Extract IFS HRES Baseline if available
if [ ! -d "results/forecasts/ifs_test.zarr" ]; then
    echo -e "\n[Step 2/4] Checking IFS HRES baseline on test set..."
    python -m src.baselines --split test --baseline ifs --output_dir results/forecasts || true
fi

# 3. Compute Metrics, Block Bootstrap CIs, and Evaluate Hypotheses
echo -e "\n[Step 3/4] Running full test set evaluation (9 combos + baselines)..."
python -m src.evaluate --split test --seed 0 --k_c 16 --forecast_dir results/forecasts --output_dir results/metrics

# 4. Generate All 7 Publication Figures
echo -e "\n[Step 4/4] Generating all 7 publication figures..."
python scripts/plot_phase7_figures.py --metrics_csv results/metrics/metrics_long.csv --forecast_dir results/forecasts --output_dir results/figures

echo "=========================================================="
echo " PHASE 7 EXECUTION COMPLETE!"
echo "=========================================================="
