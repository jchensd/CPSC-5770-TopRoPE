#!/bin/bash
#SBATCH --job-name=toprope_m3_pilot
#SBATCH --output=/gpfs/radev/project/lafferty/jc4647/TopRoPE/logs/toprope_m3_pilot_%j.out
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00

cd /gpfs/radev/project/lafferty/jc4647/TopRoPE

echo "Job ID: $SLURM_JOB_ID"
echo "Host: $(hostname)"
echo "Start time: $(date)"

nvidia-smi

/gpfs/radev/home/jc4647/.conda/envs/llm_env/bin/python -m jupyter nbconvert \
  --to notebook \
  --execute "/gpfs/radev/project/lafferty/jc4647/TopRoPE/notebooks/TopRoPE-v1-M3-pilot-run.ipynb" \
  --ExecutePreprocessor.timeout=-1 \
  --output "TopRoPE-v1-M3-pilot-run.executed.ipynb"

echo "End time: $(date)"
