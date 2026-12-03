#!/usr/bin/env bash
# Install Python deps from requirements.txt. Colab already ships torch; on RunPod/Lambda use a PyTorch image.
set -euo pipefail
cd "$(dirname "$0")/.."

pip install -q -U -r requirements.txt

python - <<'PY'
import torch, transformers, peft, mcp
from importlib.metadata import version
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("transformers", transformers.__version__, "| peft", peft.__version__, "| mcp", version("mcp"))
PY
