#!/bin/bash
#SBATCH --job-name=toprope_p7_llama31
#SBATCH --output=/gpfs/radev/project/lafferty/jc4647/TopRoPE/logs/toprope_p7_llama31_%j.out
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=48:00:00

# change into the project directory
cd /gpfs/radev/project/lafferty/jc4647/TopRoPE

# print the job id
echo "Job ID: $SLURM_JOB_ID"

# print the hostname
echo "Host: $(hostname)"

# print the start time
echo "Start time: $(date)"

# show GPU info
nvidia-smi

# execute the notebook with nbconvert
/gpfs/radev/home/jc4647/.conda/envs/llm_env/bin/python -m jupyter nbconvert \
  --to notebook \
  --execute "/gpfs/radev/project/lafferty/jc4647/TopRoPE/notebooks/TopRoPE-v2-P7-llama31-pilot-run.ipynb" \
  --ExecutePreprocessor.timeout=-1 \
  --output "TopRoPE-v2-P7-llama31-pilot-run.executed.ipynb"

# print the end time
echo "End time: $(date)"
