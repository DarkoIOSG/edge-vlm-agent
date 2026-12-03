#!/usr/bin/env bash
# Install deps. Colab already ships torch; on RunPod/Lambda use a PyTorch image.
set -euo pipefail

pip install -q -U \
  "transformers>=4.56" "accelerate>=1.2" "peft>=0.14" "trl>=0.15" \
  "datasets>=3.0" "huggingface_hub>=0.27" bitsandbytes \
  pillow num2words sentencepiece onnxruntime "mcp>=2.3"

python - <<'PY'
import torch, transformers, peft, trl
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("transformers", transformers.__version__, "| peft", peft.__version__, "| trl", trl.__version__)
PY
