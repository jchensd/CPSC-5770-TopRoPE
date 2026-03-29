#!/bin/bash
# Run this from a compute node (via salloc first):
#   salloc --partition=gpu_devel --gpus=1 --mem=64G --time=2:00:00 --cpus-per-task=4
#   bash slurm/setup_env.sh

set -e

echo "=== Setting up toprope_hs conda environment ==="

# Load modules
module load miniconda

# Create environment
conda create -n toprope_hs python=3.11 -y
conda activate toprope_hs

# Install PyTorch with CUDA
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Install ML dependencies
pip3 install \
    transformers>=4.40 \
    peft>=0.10 \
    accelerate \
    datasets \
    safetensors \
    bitsandbytes \
    scikit-learn \
    pyyaml

# Login to HuggingFace (requires token with Meta-Llama-3-8B access)
echo ""
echo "=== HuggingFace Login ==="
echo "You need a HF token with access to meta-llama/Meta-Llama-3-8B"
echo "Get one at: https://huggingface.co/settings/tokens"
echo "Then accept the license at: https://huggingface.co/meta-llama/Meta-Llama-3-8B"
echo ""
huggingface-cli login

# Verify installation
echo ""
echo "=== Verification ==="
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python -c "import transformers; print(f'Transformers: {transformers.__version__}')"
python -c "import peft; print(f'PEFT: {peft.__version__}')"
python -c "
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained('meta-llama/Meta-Llama-3-8B')
print(f'LLaMA 3 tokenizer loaded: {len(t)} tokens')
"

echo ""
echo "=== Setup complete! ==="
echo "Activate with: conda activate toprope_hs"
