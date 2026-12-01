#!/usr/bin/env bash
# ==============================================================================
# Script: scripts/run_stages_all.sh
# Description: Automatically executes Stage A (single-step 6h residual) followed
#              by Stage B (multi-step curriculum rollout fine-tuning).
# Usage:
#   bash scripts/run_stages_all.sh [condition] [seed]
# Examples:
#   bash scripts/run_stages_all.sh c0 0         # Train C0 with seed 0 (Stages A + B)
#   bash scripts/run_stages_all.sh all          # Train all conditions (C0, C1, C2) and seeds
# ==============================================================================

set -euo pipefail

COND="${1:-c0}"
SEED="${2:-0}"

# Ensure output directories exist
mkdir -p results/logs results/checkpoints

run_single() {
    local c=$1
    local s=$2
    echo "========================================================================"
    echo " [$(date '+%Y-%m-%d %H:%M:%S')] Starting FULL Training (Stage A + B)"
    echo " Condition : ${c^^}"
    echo " Seed      : ${s}"
    echo " Config    : configs/${c}.yaml"
    echo "========================================================================"

    python -m src.train \
        --config "configs/${c}.yaml" \
        --seed "$s" \
        --stage all \
        2>&1 | tee -a "results/logs/train_${c}_seed${s}.log"

    echo " [$(date '+%Y-%m-%d %H:%M:%S')] Completed Stages A + B for ${c^^} Seed ${s}!"
    echo " Checkpoints saved in: results/checkpoints/${c}_s${s}/"
    echo "========================================================================"
}

if [ "$COND" = "all" ]; then
    CONDITIONS=("c0" "c1" "c2")
    SEEDS=(0 1 2)
    for c in "${CONDITIONS[@]}"; do
        for s in "${SEEDS[@]}"; do
            run_single "$c" "$s"
        done
    done
else
    run_single "$COND" "$SEED"
fi
