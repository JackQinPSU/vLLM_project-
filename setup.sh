#!/usr/bin/env bash
# Set up a fresh Linux x86_64 GPU machine: .venv, dependencies, model download.
#   ./setup.sh
#   MODEL=Qwen/Qwen2.5-7B-Instruct ./setup.sh
# Safe to re-run.
set -eo pipefail
cd "$(dirname "$0")"

MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"

nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv

export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[[ -d .venv ]] || uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt --torch-backend=cu129

# Download now, so worker startup and trace generation don't wait on it.
hf download "$MODEL" >/dev/null
python - <<'PY'
import torch
from transformers import AutoTokenizer
from lab2 import MODEL, REVISION
AutoTokenizer.from_pretrained(MODEL, revision=REVISION)   # lab2.py generate uses this one
assert torch.cuda.is_available(), "torch can't see a GPU; check the NVIDIA driver"
print(f"torch {torch.__version__}, {torch.cuda.device_count()} GPU(s)")
PY
echo "== setup done. Next: ./workers.sh"
