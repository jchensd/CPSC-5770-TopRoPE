#!/bin/bash
#SBATCH --job-name=toprope-train
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=outputs/train_%j.out
#SBATCH --error=outputs/train_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=huifeng.su@yale.edu

module load miniconda
conda activate toprope_hs

export HF_TOKEN=$(cat ~/.cache/huggingface/token)
export HF_HOME=/home/hs855/project_pi_lm975/hs855/.cache/huggingface

cd /home/hs855/project_pi_lm975/hs855/CPSC-5770-TopRoPE/TopRoPE-HS

python scripts/train.py \
    --config "${CONFIG:-configs/baseline3.yaml}" \
    --seed "${SEED:-42}" \
    --output_dir "outputs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}"
