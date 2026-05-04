#!/bin/bash
#SBATCH --job-name=contro_m0_pilot
#SBATCH --output=/gpfs/radev/project/lafferty/jc4647/TopRoPE/logs/contro_m0_pilot_%j.out
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=48:00:00

cd /gpfs/radev/project/lafferty/jc4647/TopRoPE

echo "Job ID: $SLURM_JOB_ID"
echo "Host: $(hostname)"
echo "Start time: $(date)"

nvidia-smi

/gpfs/radev/home/jc4647/.conda/envs/llm_env/bin/python -m jupyter nbconvert \
  --to notebook \
  --execute "/gpfs/radev/project/lafferty/jc4647/TopRoPE/notebooks/TopRoPE-v3-Controversy-M0-pilot-sweep.ipynb" \
  --ExecutePreprocessor.timeout=-1 \
  --output "TopRoPE-v3-Controversy-M0-pilot-sweep.executed.ipynb" \
  --output-dir "/gpfs/radev/project/lafferty/jc4647/TopRoPE/notebooks"

echo "End time: $(date)"
