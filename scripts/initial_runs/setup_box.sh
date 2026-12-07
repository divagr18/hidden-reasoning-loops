#!/usr/bin/env bash
set -euo pipefail

# Setup script for Blackwell g7e (RTX PRO 6000 96 GB, CUDA 13.0 / driver 580+)
mkdir -p ~/inkling-loop
cd ~/inkling-loop

if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

if [ ! -d .venv ]; then
    uv venv -p 3.12 .venv
fi
source .venv/bin/activate

# Blackwell cu130 PyTorch + transformers>=5.25 + kernels (for NVFP4) + peft
uv pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu130
uv pip install --upgrade "transformers[kernels]>=5.25.0" accelerate peft scipy datasets matplotlib huggingface_hub hf_transfer tiktoken protobuf sentencepiece
uv pip install -e . --no-deps

python -c "import torch, transformers, peft, kernels; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, 'transformers:', transformers.__version__)"
