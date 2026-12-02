# edge-vlm-agent

On-device driver-assist VLM agent: a small vision-language model is fine-tuned on driving-scene VQA, quantized for CPU/NPU-class edge hardware, exposed as MCP tools, and orchestrated by an offline agent.

## Why
NXP positions the i.MX 95 (6x Cortex-A55 + ~2 TOPS eIQ Neutron NPU) for LLMs under ~4B parameters. A VLM adds image-encoder cost on top, so this project starts at 500M.
This project measures the full concept-to-hardware loop: fine-tune → evaluate → quantize → benchmark → wrap as tools → agent.

## Model choice
| Role | Model | Why |
|---|---|---|
| Primary | `HuggingFaceTB/SmolVLM-500M-Instruct` | Realistic edge budget; llama.cpp GGUF support (Q8_0; Q4 degrades quality) |
| Stretch | `Qwen/Qwen2.5-VL-3B-Instruct` | Quality upper bound; close to NXP's ~4B LLM figure, so not assumed to fit |

## Data
DriveLM-nuScenes v1.1 (gated on HF: `OpenDriveLab/DriveLM`, accept terms first).
- Front camera only (`CAM_FRONT`), QA categories: perception, planning, behavior. QA about other cameras or off-view directions (e.g. "back right") is dropped.
- Bounding-box and open "comment" questions are dropped. Object positions are percent of image width and height.
- **Split by scene**, not by frame → no leakage between adjacent frames.

## Success metrics (fill in as you go)
| Metric | Base (F16) | Base + Q8 GGUF | Fine-tuned (F16) | FT + Q8 GGUF |
|---|---|---|---|---|
| Accuracy (LLM-judge / exact) | | | | |
| Latency per answer (CPU) | | 53.2 s (n=1) | | |
| Tokens/s, answer only (CPU) | | 6.4 (n=1) | | |
| Peak RAM (CPU) | | 0.93 GiB | | |
| Model size on disk | | 521 MiB (417 + 104 mmproj) | | |

All CPU numbers come from one machine with the same thread count (Day 1: Intel Xeon @ 2.00GHz, 2 threads, Colab, one photo; rerun every column in one session before comparing). They are relative, not i.MX 95 figures. Fine-tuning targets accuracy; quantization targets latency, RAM and size.

## Layout
```
src/prepare_data.py     DriveLM → train/val/test JSONL (scene-level split)
src/train_lora.py       LoRA fine-tuning (language-model attention only) with validation loss
src/smoke_test.py       Load VLM, answer one question, time it
src/mini_vlm.py         SmolVLM-500M architecture from scratch (learning only, random weights)
scripts/setup_env.sh    Install Python deps (Colab / RunPod)
scripts/llamacpp_baseline.sh  Build llama.cpp (CPU), run GGUF baseline, record latency + peak RSS
notebooks/day1_setup.ipynb    Colab: setup → data → smoke test
notebooks/day2_lora.ipynb     Colab: overfit check → LoRA run → before/after answers
docs/nxp_notes.md       NXP edge AI talking points
```

## Plan
- [x] Day 1 — scope, env, data, baseline
- [ ] Day 2 — LoRA / QLoRA fine-tune
- [ ] Day 3 — evaluation (accuracy, latency, memory)
- [ ] Day 4 — quantize + edge benchmark
- [ ] Day 5 — MCP server + agent
- [ ] Day 6 — polish, demo GIF, apply
