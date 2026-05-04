#!/bin/bash
#SBATCH --job-name=contro_m7_fixed_lennorm_rerun_pilot
#SBATCH --output=/gpfs/radev/pi/lafferty/jc4647/TopRoPE/logs/contro_m7_fixed_lennorm_rerun_pilot_%j.out
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint="a100|l40s|h100|h200"
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00

set -euo pipefail

cd /gpfs/radev/pi/lafferty/jc4647/TopRoPE

echo "Job ID: $SLURM_JOB_ID"
echo "Host: $(hostname)"
echo "Start time: $(date)"

# default wandb to offline mode for safety on HPC compute nodes; override by exporting WANDB_MODE=online before sbatch if online logging works on your cluster
export WANDB_MODE="${WANDB_MODE:-offline}"

# default the wandb project name so the notebook picks it up automatically
export WANDB_PROJECT="${WANDB_PROJECT:-toprope-controversy}"

echo "WANDB_MODE: $WANDB_MODE"
echo "WANDB_PROJECT: $WANDB_PROJECT"

nvidia-smi

/gpfs/radev/home/jc4647/.conda/envs/llm_env/bin/python -m jupyter nbconvert \
  --to notebook \
  --execute "/gpfs/radev/pi/lafferty/jc4647/TopRoPE/notebooks/TopRoPE-v3-Controversy-M7-fixed-lennorm-rerun-pilot-run.ipynb" \
  --ExecutePreprocessor.timeout=-1 \
  --output "TopRoPE-v3-Controversy-M7-fixed-lennorm-rerun-pilot-run.executed.ipynb" \
  --output-dir "/gpfs/radev/pi/lafferty/jc4647/TopRoPE/notebooks"

echo "End time: $(date)"
