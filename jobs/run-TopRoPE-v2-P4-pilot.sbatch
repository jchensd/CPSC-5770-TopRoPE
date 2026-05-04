#!/bin/bash
#SBATCH --job-name=toprope_p4_llama3
#SBATCH --output=/gpfs/radev/project/lafferty/jc4647/TopRoPE/logs/toprope_p4_llama3_%j.out
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=48:00:00

cd /gpfs/radev/project/lafferty/jc4647/TopRoPE

echo "Job ID: $SLURM_JOB_ID"
echo "Host: $(hostname)"
echo "Start time: $(date)"

nvidia-smi

/gpfs/radev/home/jc4647/.conda/envs/llm_env/bin/python -m jupyter nbconvert \
  --to notebook \
  --execute "/gpfs/radev/project/lafferty/jc4647/TopRoPE/notebooks/TopRoPE-v2-P4-pilot-run.ipynb" \
  --ExecutePreprocessor.timeout=-1 \
  --output "TopRoPE-v2-P4-pilot-run.executed.ipynb"

echo "End time: $(date)"
