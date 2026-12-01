#!/bin/bash
# Phase 6 Execution Script (Bash / Linux / Git Bash)
set -euo pipefail

echo "=========================================================="
echo " STARTING PHASE 6: CLASSICAL POST-PROCESSING (P1 & P2)"
echo "=========================================================="

mkdir -p results/post_params results/figures results/forecasts

# 1. Run Unit Tests
echo -e "\n[Step 1/4] Running Phase 6 Unit Tests..."
pytest tests/test_post.py -v

# 2. Fit P1 (Unsharp) and P2 (Wiener) on VALIDATION forecasts
CONDITIONS=("C0" "C1" "C2")

echo -e "\n[Step 2/4] Fitting post-processing parameters on validation forecasts..."
for COND in "${CONDITIONS[@]}"; do
    VAL_STORE="results/forecasts/${COND}_seed0_val.zarr"
    if [ -d "$VAL_STORE" ]; then
        echo "--> Fitting P1 & P2 for condition: $COND (seed 0)"
        python scripts/fit_post.py --cond "$COND" --seed 0
    else
        echo "--> [Notice] Validation store $VAL_STORE not found. Skipping $COND fitting."
    fi
done

# 3. Apply frozen P1 and P2 to TEST forecasts
echo -e "\n[Step 3/4] Applying frozen post-processors to test forecasts (ALLOW_TEST=1)..."
export ALLOW_TEST=1

for COND in "${CONDITIONS[@]}"; do
    TEST_STORE="results/forecasts/${COND}_seed0_test.zarr"
    COND_LOWER=$(echo "$COND" | tr '[:upper:]' '[:lower:]')
    P1_PARAM="results/post_params/p1_${COND_LOWER}_seed0.json"
    P2_PARAM="results/post_params/p2_${COND_LOWER}_seed0.npz"

    if [ -d "$TEST_STORE" ] && [ -f "$P1_PARAM" ] && [ -f "$P2_PARAM" ]; then
        echo "--> Applying P1 & P2 to test store: $TEST_STORE"
        python scripts/apply_post.py --cond "$COND" --seed 0 --split test
    else
        echo "--> [Notice] Test store $TEST_STORE or param files not found. Skipping $COND application."
    fi
done

# 4. Generate Diagnostic Verification Plots
echo -e "\n[Step 4/4] Generating Phase 6 diagnostic plots..."
for COND in "${CONDITIONS[@]}"; do
    P0_STORE="results/forecasts/${COND}_seed0_test.zarr"
    P1_STORE="results/forecasts/${COND}_seed0_test_P1.zarr"
    P2_STORE="results/forecasts/${COND}_seed0_test_P2.zarr"
    TR_STORE="results/forecasts/truth_test.zarr"

    if [ -d "$P0_STORE" ] && [ -d "$P1_STORE" ] && [ -d "$P2_STORE" ] && [ -d "$TR_STORE" ]; then
        echo "--> Generating spot check plot for condition: $COND"
        python scripts/plot_post_check.py --cond "$COND" --seed 0 --split test --lead-hours 72
    fi
done

echo "=========================================================="
echo " PHASE 6 EXECUTION COMPLETE!"
echo "=========================================================="
