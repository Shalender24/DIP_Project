#!/bin/bash
# ==============================================================================
# SLURM Submission Script: Train C0, C1, and C2 (Stage A + B) Automatically
# ==============================================================================
#SBATCH --job-name=dip_train_all
#SBATCH --account=def-yourpi           # <-- CHANGE to your PI's account name
#SBATCH --time=48:00:00                # Time limit (48 hours for all 3 conditions)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4              # CPU cores
#SBATCH --mem=32G                      # Host RAM
#SBATCH --gres=gpu:1                   # 1 GPU
#SBATCH --output=results/logs/%x_%j.out
#SBATCH --error=results/logs/%x_%j.err

echo "========================================================================"
echo "Job started on $(hostname) at $(date)"
echo "Allocated GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "========================================================================"

# Load modules and virtual environment
module purge
module load python/3.10 cuda/12.2
source ~/venvs/dip_env/bin/activate

cd $SLURM_SUBMIT_DIR
mkdir -p results/logs results/checkpoints

CONDITIONS=("c0" "c1" "c2")
SEED=0

for COND in "${CONDITIONS[@]}"; do
    echo "========================================================================"
    echo " [$(date '+%Y-%m-%d %H:%M:%S')] Starting Condition: ${COND^^} (Stage A + B) | Seed: ${SEED}"
    echo "========================================================================"

    python -m src.train \
        --config "configs/${COND}.yaml" \
        --seed "$SEED" \
        --stage all \
        2>&1 | tee -a "results/logs/train_${COND}_seed${SEED}.log"

    echo " [$(date '+%Y-%m-%d %H:%M:%S')] Finished Condition: ${COND^^} | Seed: ${SEED}"
done

echo "========================================================================"
echo "All conditions (C0, C1, C2) completed successfully at $(date)"
echo "========================================================================"
