#!/bin/bash
#SBATCH --job-name=contro_p0_wandb_h100_e8
#SBATCH --output=/gpfs/radev/pi/lafferty/jc4647/TopRoPE/logs/contro_p0_wandb_h100_e8_%j.out
#SBATCH --partition=gpu
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00

set -euo pipefail

cd /gpfs/radev/pi/lafferty/jc4647/TopRoPE

echo "Job ID: $SLURM_JOB_ID"
echo "Host: $(hostname)"
echo "Start time: $(date)"

export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_PROJECT="${WANDB_PROJECT:-toprope-controversy}"

echo "WANDB_MODE: $WANDB_MODE"
echo "WANDB_PROJECT: $WANDB_PROJECT"

nvidia-smi

/gpfs/radev/home/jc4647/.conda/envs/llm_env/bin/python -m jupyter nbconvert \
  --to notebook \
  --execute "/gpfs/radev/pi/lafferty/jc4647/TopRoPE/notebooks/TopRoPE-v4-P0-wandb-llama31-Controversy-pilot-run.ipynb" \
  --ExecutePreprocessor.timeout=-1 \
  --output "TopRoPE-v4-P0-wandb-llama31-Controversy-pilot-run.executed.ipynb" \
  --output-dir "/gpfs/radev/pi/lafferty/jc4647/TopRoPE/notebooks"

echo "End time: $(date)"
