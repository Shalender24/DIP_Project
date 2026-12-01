#!/bin/bash
# ==============================================================================
# SLURM Submission Script for Digital Research Alliance of Canada (GPU)
# Description: Submits automatic Stage A + Stage B training job
# ==============================================================================
#SBATCH --job-name=dip_train_stages
#SBATCH --account=def-yourpi           # <-- CHANGE to your PI's allocation (e.g. def-profname)
#SBATCH --time=12:00:00                # Wall time limit (H100 completes training in 2-4 hours)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8              # CPU cores for fast parallel data loading
#SBATCH --mem=64G                      # Host RAM for 1.0 degree in-memory batches
#SBATCH --gres=gpu:1                   # Request 1 GPU (H100/A100/V100)
#SBATCH --output=results/logs/%x_%j.out
#SBATCH --error=results/logs/%x_%j.err

echo "========================================================================"
echo "Job ID               : $SLURM_JOB_ID"
echo "Running on node      : $SLURMD_NODENAME"
echo "CUDA_VISIBLE_DEVICES : ${CUDA_VISIBLE_DEVICES:-Not Set}"
echo "Allocated GPU        : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "Started at           : $(date)"
echo "========================================================================"

# 1. Load modules matching the virtual environment (Python 3.11)
module purge
module load python/3.11 cuda/12.2
source ~/venvs/dip_env/bin/activate

# 2. Change to submit directory
cd $SLURM_SUBMIT_DIR

# 3. Ensure required directories exist
mkdir -p results/logs results/checkpoints

# 4. Run Stage A + Stage B
# Change "c0" and "0" as desired (or pass arguments: sbatch submit_stages.slurm c1 0)
COND="${1:-c0}"
SEED="${2:-0}"

bash scripts/run_stages_all.sh "$COND" "$SEED"

echo "========================================================================"
echo "Job finished at  : $(date)"
echo "========================================================================"
