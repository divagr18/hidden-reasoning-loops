#!/usr/bin/env bash
# Same package versions as the original runs (results/logs/setup.log)
set -euo pipefail
cd ~/inkling-loop
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install torch==2.15.0 torchvision "transformers[kernels]==5.26.0" accelerate==1.16.0 peft==0.22.0 kernels==0.19.1 \
  datasets==5.2.0 tiktoken==0.14.0 scipy huggingface_hub protobuf sentencepiece
uv pip install -e . --no-deps
for _ in $(seq 12); do mountpoint -q /opt/dlami/nvme && break; sleep 5; done
if mountpoint -q /opt/dlami/nvme; then sudo chown ubuntu /opt/dlami/nvme; export HF_HOME=/opt/dlami/nvme/hf; fi
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"
python -c "from huggingface_hub import snapshot_download as d; d('thinkingmachines/TML-d24-varloop-research')"
