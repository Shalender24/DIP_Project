#!/bin/bash
# ==============================================================================
# SLURM Job Array: Train C0, C1, and C2 in PARALLEL (Each on its own GPU)
# Finishes 3x faster than running sequentially!
# ==============================================================================
#SBATCH --job-name=dip_array
#SBATCH --account=def-yourpi           # <-- CHANGE to your PI's account name
#SBATCH --array=0-2                    # Task 0=c0, 1=c1, 2=c2
#SBATCH --time=16:00:00                # Time limit per condition
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --output=results/logs/%x_%A_%a.out
#SBATCH --error=results/logs/%x_%A_%a.err

module purge
module load python/3.10 cuda/12.2
source ~/venvs/dip_env/bin/activate

cd $SLURM_SUBMIT_DIR
mkdir -p results/logs results/checkpoints

CONDITIONS=("c0" "c1" "c2")
CURRENT_COND="${CONDITIONS[$SLURM_ARRAY_TASK_ID]}"
SEED=0

echo "Running Condition: ${CURRENT_COND^^} (Task ID: $SLURM_ARRAY_TASK_ID) on $(hostname)"

python -m src.train \
    --config "configs/${CURRENT_COND}.yaml" \
    --seed "$SEED" \
    --stage all

echo "Condition ${CURRENT_COND^^} Completed at $(date)"
