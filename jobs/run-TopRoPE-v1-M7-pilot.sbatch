#!/bin/bash
#SBATCH --job-name=toprope_m7_pilot
#SBATCH --output=/gpfs/radev/project/lafferty/jc4647/TopRoPE/logs/toprope_m7_pilot_%j.out
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00

# stop on the first shell error
set -euo pipefail

# change into the project directory
cd /gpfs/radev/project/lafferty/jc4647/TopRoPE

# print the job id
echo "Job ID: $SLURM_JOB_ID"

# print the hostname
echo "Host: $(hostname)"

# print the start time
echo "Start time: $(date)"

# print GPU status
nvidia-smi

# execute the notebook with nbconvert
/gpfs/radev/home/jc4647/.conda/envs/llm_env/bin/python -m jupyter nbconvert \
  --to notebook \
  --execute "/gpfs/radev/project/lafferty/jc4647/TopRoPE/notebooks/TopRoPE-v1-M7-pilot-run.ipynb" \
  --ExecutePreprocessor.timeout=-1 \
  --output "TopRoPE-v1-M7-pilot-run.executed.ipynb" \
  --output-dir "/gpfs/radev/project/lafferty/jc4647/TopRoPE/notebooks"

# print the end time
echo "End time: $(date)"
