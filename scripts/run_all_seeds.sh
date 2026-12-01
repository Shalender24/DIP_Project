#!/usr/bin/env bash
set -e

CONDITIONS=("c0" "c1" "c2")
SEEDS=(0 1 2)

for COND in "${CONDITIONS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        echo "=== Running Training: Condition $COND | Seed $SEED ==="
        python -m src.train --config "configs/${COND}.yaml" --seed "$SEED"
    done
done
