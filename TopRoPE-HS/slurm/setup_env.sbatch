#!/bin/bash
#SBATCH --job-name=setup-env
#SBATCH --partition=gpu_devel
#SBATCH --gpus=1
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=4
#SBATCH --output=outputs/setup_env_%j.out
#SBATCH --error=outputs/setup_env_%j.err

set -e

echo "=== Setting up toprope_hs conda environment ==="
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'none detected')"

# Load modules
module load miniconda

# Create environment
conda create -n toprope_hs python=3.11 -y
source activate toprope_hs

# Install PyTorch with CUDA
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Install ML dependencies
pip3 install \
    "transformers>=4.40" \
    "peft>=0.10" \
    accelerate \
    datasets \
    safetensors \
    bitsandbytes \
    scikit-learn \
    pyyaml

# Verify
echo ""
echo "=== Verification ==="
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA available: {torch.cuda.is_available()}')"
python -c "import transformers; print(f'Transformers: {transformers.__version__}')"
python -c "import peft; print(f'PEFT: {peft.__version__}')"

echo ""
echo "=== Environment setup complete ==="
echo "Next steps:"
echo "  1. Run: huggingface-cli login (interactively, from a terminal)"
echo "  2. Then submit training jobs"
