#!/bin/bash
#SBATCH --job-name=rebuild-struct
#SBATCH --partition=devel
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=outputs/rebuild_structural_%j.out
#SBATCH --error=outputs/rebuild_structural_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=huifeng.su@yale.edu

module load miniconda
conda activate toprope_hs

cd /home/hs855/project_pi_lm975/hs855/CPSC-5770-TopRoPE/TopRoPE-HS

python src/data/rebuild_structural_tasks.py
