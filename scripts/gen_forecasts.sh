#!/usr/bin/env bash
# ==============================================================================
# Phase 5: Complete Forecast and Baseline Generation Pipeline
# ==============================================================================
# Usage:
#   bash scripts/gen_forecasts.sh [--split val|test|all] [--device cuda|cpu]
# ==============================================================================
set -euo pipefail

SPLIT=${1:-all}
DEVICE=${2:-cuda}

# Activate virtual environment if present
if [ -d ".venv" ]; then
    if [ -f ".venv/bin/activate" ]; then
        source .venv/bin/activate
    elif [ -f ".venv/Scripts/activate" ]; then
        source .venv/Scripts/activate
    fi
fi

mkdir -p results/forecasts results/figures

echo "================================================================="
echo " Starting Phase 5 Forecast Generation: Split=${SPLIT}, Device=${DEVICE}"
echo "================================================================="

run_split() {
    local target_split=$1
    echo "-----------------------------------------------------------------"
    echo " Processing Split: ${target_split}"
    echo "-----------------------------------------------------------------"

    if [ "${target_split}" == "test" ]; then
        export ALLOW_TEST=1
    fi

    # 1. Generate Baselines (truth, persistence, climatology, and ifs if test)
    echo "[1/7] Building baselines for ${target_split}..."
    python -m src.baselines --split "${target_split}" --baseline all --output_dir results/forecasts

    # 2. Condition C0 Forecasts (Best Stage B and Best Stage A)
    echo "[2/7] Generating C0 seed 0 (${target_split})..."
    python -m src.forecast --checkpoint results/checkpoints/C0/seed0/best.pt --split "${target_split}" --device "${DEVICE}"
    python -m src.forecast --checkpoint results/checkpoints/C0/seed0/best_stageA.pt --split "${target_split}" --device "${DEVICE}"

    # 3. Condition C1 Forecasts (Best Stage B and Best Stage A)
    echo "[3/7] Generating C1 seed 0 (${target_split})..."
    python -m src.forecast --checkpoint results/checkpoints/C1/seed0/best.pt --split "${target_split}" --device "${DEVICE}"
    python -m src.forecast --checkpoint results/checkpoints/C1/seed0/best_stageA.pt --split "${target_split}" --device "${DEVICE}"

    # 4. Condition C2 Forecasts (Best Stage B and Best Stage A)
    echo "[4/7] Generating C2 seed 0 (${target_split})..."
    python -m src.forecast --checkpoint results/checkpoints/C2/seed0/best.pt --split "${target_split}" --device "${DEVICE}"
    python -m src.forecast --checkpoint results/checkpoints/C2/seed0/best_stageA.pt --split "${target_split}" --device "${DEVICE}"

    # 5. Diagnostic Spot Plot (Day 3 Lead = 72h)
    echo "[5/7] Generating diagnostic spot plot for ${target_split}..."
    python scripts/plot_forecast_check.py \
        --forecast "results/forecasts/C0_seed0_${target_split}.zarr" \
        --truth "results/forecasts/truth_${target_split}.zarr" \
        --output "results/figures/forecast_spot_check_${target_split}.png" \
        --lead_hours 72
}

if [ "${SPLIT}" == "val" ]; then
    run_split "val"
elif [ "${SPLIT}" == "test" ]; then
    run_split "test"
elif [ "${SPLIT}" == "all" ]; then
    run_split "val"
    run_split "test"
else
    echo "Unknown split: ${SPLIT}. Choose val, test, or all."
    exit 1
fi

echo "================================================================="
echo " Phase 5 Forecast Generation Completed Successfully!"
echo " Results available in results/forecasts/ and results/figures/"
echo "================================================================="
