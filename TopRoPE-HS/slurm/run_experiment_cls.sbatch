#!/bin/bash
#SBATCH --job-name=toprope-cls
#SBATCH --partition=gpu_h200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=outputs/%x_%j.out
#SBATCH --error=outputs/%x_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=huifeng.su@yale.edu

module load miniconda
conda activate toprope_hs

export HF_TOKEN=$(cat ~/.cache/huggingface/token)
export HF_HOME=/home/hs855/project_pi_lm975/hs855/.cache/huggingface

cd /home/hs855/project_pi_lm975/hs855/CPSC-5770-TopRoPE/TopRoPE-HS

python scripts/run_experiment_cls.py \
    --config "${CONFIG}" \
    --seed "${SEED:-42}" \
    ${STAGE1_DIR:+--stage1_dir "$STAGE1_DIR"} \
    --output_dir "outputs/${SLURM_JOB_NAME}_seed${SEED:-42}"
