#!/bin/bash
#SBATCH --job-name=dip_phase5_forecasts
#SBATCH --output=results/logs/forecasts_%j.out
#SBATCH --error=results/logs/forecasts_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:1

set -euo pipefail

echo "Job $SLURM_JOB_ID started on $(hostname) at $(date)"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-Not Set}"
mkdir -p results/logs results/forecasts results/figures

# Environment setup
if [ -d "$HOME/venvs/dip_env" ]; then
    module purge
    module load python/3.11 cuda/12.2
    source "$HOME/venvs/dip_env/bin/activate"
elif [ -d ".venv" ]; then
    source .venv/bin/activate
fi

# Execute Phase 5 Pipeline
bash scripts/gen_forecasts.sh all cuda

echo "Job $SLURM_JOB_ID finished at $(date)"
