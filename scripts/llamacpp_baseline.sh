#!/usr/bin/env bash
# CPU-only baseline (Linux): build llama.cpp, run the stock SmolVLM GGUF on one image,
# record wall time + peak RSS. Use it to compare quantizations on the SAME machine;
# it does not predict speed on an i.MX 95 (Cortex-A55).
# Usage: bash scripts/llamacpp_baseline.sh path/to/image.jpg [threads] [quant]
set -euo pipefail
IMG=${1:?image path}
CORES=$(nproc)
THREADS=${2:-$CORES}
if [ "$THREADS" -gt "$CORES" ]; then
  echo "Only $CORES cores available: using $CORES threads instead of $THREADS" >&2
  THREADS=$CORES
fi
QUANT=${3:-Q8_0}               # SmolVLM-500M ships F16 / Q8_0 (Q4 degrades quality)
if [ ! -x /usr/bin/time ]; then
  echo "Missing /usr/bin/time. Install it first: apt-get install -y time" >&2
  exit 1
fi
MODEL="ggml-org/SmolVLM-500M-Instruct-GGUF:${QUANT}"

if [ ! -x llama.cpp/build/bin/llama-mtmd-cli ]; then
  # Reuse an earlier clone so a failed build can resume.
  [ -d llama.cpp/.git ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp
  cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
  # Limit jobs: a bare -j starts unlimited compilers and runs out of RAM on Colab.
  cmake --build llama.cpp/build -j "$CORES" --target llama-mtmd-cli
fi

mkdir -p results
echo "CPU: $(lscpu | sed -n 's/^Model name: *//p' | head -1) | cores: $CORES | threads: $THREADS" \
  | tee results/baseline_${QUANT}_t${THREADS}.cpu.txt
LOG=results/baseline_${QUANT}_t${THREADS}.log
# -lv 4: llama.cpp hides its timing lines at the default verbosity.
if ! /usr/bin/time -v llama.cpp/build/bin/llama-mtmd-cli -hf "$MODEL" -t "$THREADS" \
  --image "$IMG" -p "Describe the driving scene and any hazards in one sentence." \
  -n 64 --temp 0 -lv 4 2> "$LOG"; then
  echo "Run failed. Last lines of $LOG:" >&2
  tail -n 30 "$LOG" >&2
  exit 1
fi

grep -E "encoded in|decoded|load time|eval time|total time" "$LOG" || echo "No timing lines found in $LOG" >&2
grep -E "Maximum resident set size|Elapsed \(wall" "$LOG"
