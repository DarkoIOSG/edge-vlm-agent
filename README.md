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

## Results
| | Base, Q8 | Fine-tuned, F16 | Fine-tuned, Q8 | Fine-tuned, Q8, 2 tiles |
|---|---|---|---|---|
| Test score (1,600 rows, Day 3 rules) | 0.19 | 0.59 | **0.59** | 0.57 |
| CPU seconds per answer | 6.94 | 15.43 | 6.91 | **1.79** |
| Peak RAM | 1.24 GiB | 1.37 GiB | 1.24 GiB | 1.21 GiB |
| Size on disk (language model + vision) | 520 MB | 973 MB | 520 MB | 520 MB |

For reference: the no-image baseline scores 0.54, and the unquantized base model scores 0.20 in PyTorch.

CPU numbers are medians over 20 test photos. They come from llama.cpp built for the CPU only (no Metal, no Accelerate), with 6 threads on an Apple M4 Pro. They are relative numbers, not i.MX 95 figures (see Day 4). Day 1's 53.2 s came from a different machine (2 Colab Xeon threads).

## Fine-tuning (Day 2)
LoRA on the language model's attention (q/k/v/o in all 32 layers). The vision encoder, connector and original weights stay frozen.

| Setting | Value |
|---|---|
| Trainable parameters | 3.28M of 507M (0.64%); adapter 13 MB |
| LoRA | rank 16, alpha 32, dropout 0.05 |
| Data | 2,000 train rows × 2 epochs; loss on answer tokens only |
| Batch | 2 × 4 accumulation = 8 rows per update, 500 updates |
| Optimizer | AdamW 2e-4, 5% warmup, cosine decay, gradient clip 1.0 |
| Image | longest edge 1536 → 7 tiles, same as the llama.cpp baseline |
| Hardware | Apple M4 Pro, 24 GB, MPS, fp32: 56 min |

Validation loss: 200 rows from scenes not used in training, mean per answer token.

| | Before | Epoch 1, mid | Epoch 1, end | Epoch 2, mid | Epoch 2, end |
|---|---|---|---|---|---|
| Val loss | 2.60 | 0.80 | 0.62 | 0.57 | **0.56** |
| Train loss | | 1.30 | 0.55 | 0.44 | 0.40 |

Before the real run, the same script memorized 8 rows (loss 1.99 → 0.003), which checks the answer-only label mask and the training loop.

First look at 8 validation photos (not a score; Day 3 evaluates the test split):

| Question | Ground truth | Base | Fine-tuned |
|---|---|---|---|
| Is the object at (49, 58) one the ego vehicle should consider? | Yes. | No. | Yes. |
| Status of the object at (69, 56)? | Moving. | "The image does not provide any information…" | Moving. |
| Safe actions for the ego vehicle? | Brake gently to a stop. | "The image does not depict any specific actions…" | Keep going at the same speed, decelerate gradually without braking. |
| Predict the behavior of the ego vehicle. | Going straight. Not moving. | The vehicle is driving. | Going straight. Driving fast. |

Exact matches went from 0/8 to 3/8. The base model mostly refuses; the fine-tuned model answers in DriveLM's format. Its errors are about motion (is the ego car or an object moving?), which one still frame cannot show: the labels come from nuScenes tracking and ego-motion data across frames.

Notes: batch 4 needed ~22 GB on the 24 GB Mac and swapped (about 3× slower); batch 2 × accum 4 keeps 8 rows per update. The adapter is not in git (`outputs/` is ignored).

## Evaluation (Day 3)
The test set has 1,600 rows from 69 scenes. None of these scenes were used for training or for choosing the checkpoint. `src/predict.py` saves every answer and `src/score.py` grades them by question group:

| Group | Rows | Rule |
|---|---|---|
| yes/no | 394 | the first yes/no word of the answer matches |
| behavior | 109 | direction sentence and speed sentence, each an exact match |
| short (≤ 4 words) | 670 | exact match after lowercasing and removing punctuation and a/an/the |
| long | 427 | word-overlap F1 |

- **No-image baseline:** for each question template, the most common training answer. It uses no model and no photo. It is strong on DriveLM because many questions have one dominant answer: for example, all 66 "probability of colliding if it goes straight" questions are answered "Low."
- **Gray-picture check:** the fine-tuned model with every photo replaced by plain gray of the same size.

| Group | Metric | No-image baseline | Base | Fine-tuned | Fine-tuned, gray picture |
|---|---|---|---|---|---|
| yes/no | accuracy | 0.65 | 0.56 | **0.75** | 0.37 |
| behavior | direction | 0.72 | 0.00 | 0.72 | 0.00 |
| behavior | speed | 0.10 | 0.00 | **0.25** | 0.00 |
| short | exact | 0.53 | 0.00 | **0.56** | 0.49 |
| long | F1 | 0.58 | 0.22 | 0.57 | 0.53 |
| all | mean score | 0.54 | 0.20 | **0.59** | 0.44 |

95% intervals are about ±0.02 for "all" and ±0.03 to ±0.08 per group (`score.py` prints them).

What the numbers show:
- **Fine-tuning raises the score from 0.20 to 0.59.** The base model refuses 31% of the questions ("The image does not provide enough information…"). It also answers in its own style, such as "0.07." where the reference is "Low.", which exact matching does not credit. An LLM judge would score the base model somewhat higher.
- **The fine-tuned model beats the no-image baseline, but only a little:** +0.043 ± 0.018 per row (paired). The gain comes from questions that need the photo:

  | Question | No-image baseline | Fine-tuned |
  |---|---|---|
  | yes/no | 0.65 | 0.75 |
  | "Any traffic element in front?" | 0.49 | 0.65 |
  | Object descriptions | 0.06 | 0.19 |
  | Ego speed | 0.10 | 0.25 |

  Where one answer dominates (target action, collision probability, safe actions), it gives the same answer as the baseline.
- **It does look at the photo.** With a gray picture, 51% of its answers change and the score drops by 0.150 ± 0.021. The gray answers fit an empty picture: "No." to parked cars, "No" to traffic elements, "White." for object descriptions.
- **Speed from one frame is the weakest part (0.25).** A still photo shows clues, such as a red light or a queue of cars, but not motion.

Not tried yet: training on all 13,032 rows, LoRA on the MLP or connector, and several frames as input.

## Quantization and edge benchmark (Day 4)
How the files are made:
1. `merge_lora.py` folds the adapter into the weights: W + (α/r)·B·A.
2. llama.cpp's `convert_hf_to_gguf.py` writes the language model and the vision encoder + connector (the "mmproj" file) as separate GGUF files.
3. `llama-quantize` makes the Q8_0 and Q4_K_M versions.

Base and fine-tuned share one vision file, because LoRA only changed the language model. The vision file stores the image size (1536, so 7 tiles, as in training).

Checks before trusting the numbers:
- The merged model gives the same answers as base + adapter: 32 of 32.
- GGUF F16 gives the same answers as PyTorch on 1,592 of 1,600 rows, with the same score. `predict_gguf.py` sends llama-server exactly the Hugging Face prompt, because llama.cpp's own chat template adds a space after "User:".

Accuracy on the 1,600 test rows: `predict_gguf.py` through llama-server, scored with `score.py`. The paired column is each version's score minus the F16 score, row by row.

| Version | Language model | Vision | Tiles | Score | vs F16 (paired) | Same answers as F16 |
|---|---|---|---|---|---|---|
| Fine-tuned F16 | F16 | F16 | 7 | 0.59 | | |
| Fine-tuned Q8, F16 vision | Q8_0 | F16 | 7 | 0.59 | +0.001 ± 0.005 | 96% |
| Fine-tuned Q8 | Q8_0 | Q8_0 | 7 | 0.59 | +0.003 ± 0.005 | 96% |
| Fine-tuned Q4_K_M | Q4_K_M | Q8_0 | 7 | 0.57 | −0.012 ± 0.012 | 76% |
| Fine-tuned Q8, 5 tiles | Q8_0 | Q8_0 | 5 | 0.58 | −0.005 ± 0.008 | 90% |
| Fine-tuned Q8, 2 tiles | Q8_0 | Q8_0 | 2 | 0.57 | −0.013 ± 0.012 | 81% |
| Base Q8 | Q8_0 | Q8_0 | 7 | 0.19 | | |

Speed and memory: `bench_gguf.py` runs `llama-mtmd-cli` (CPU-only build, 6 threads) on 20 test photos, one process per photo. The versions take turns photo by photo.
- **Encode:** the vision encoder.
- **Prefill:** the language model reading the image tokens and the question.
- **Answer:** encode + prefill + writing.

| Version | Size MB | Tiles | Encode s | Prefill s | Write tok/s | Answer s | Peak RAM GiB |
|---|---|---|---|---|---|---|---|
| Fine-tuned F16 + F16 vision | 973 | 7 | 12.38 | 3.10 | 71 | 15.43 | 1.37 |
| Fine-tuned Q8 + F16 vision | 607 | 7 | 12.26 | 0.82 | 111 | 13.13 | 1.32 |
| Fine-tuned Q8 + Q8 vision | 520 | 7 | 6.19 | 0.70 | 129 | 6.91 | 1.24 |
| Fine-tuned Q4_K_M + Q8 vision | 393 | 7 | 6.51 | 1.78 | 101 | 8.34 | 0.86 |
| Fine-tuned Q8 + Q8 vision | 520 | 5 | 4.33 | 0.48 | 134 | 4.83 | 1.22 |
| Fine-tuned Q8 + Q8 vision | 520 | 2 | 1.59 | 0.18 | 160 | 1.79 | 1.21 |
| Fine-tuned Q4_K_M + Q8 vision | 393 | 2 | 1.75 | 0.53 | 118 | 2.30 | 0.83 |
| Base Q8 + Q8 vision | 520 | 7 | 6.15 | 0.70 | 151 | 6.94 | 1.24 |

What the numbers show:
- **The vision encoder is 76–94% of every answer on the CPU,** so it is the part to optimize. Writing the answer takes almost no time.
- **Fewer tiles is the biggest lever.** Going from 7 to 2 tiles is 3.9× faster (6.91 → 1.79 s) for −0.013 ± 0.012 score.
- **Quantizing the vision encoder to Q8 halves its time** (12.3 → 6.2 s) with no measurable accuracy cost.
- **Q8_0 is the right choice for the language model.** It matches F16 accuracy and its prefill is 4× faster on this CPU.
- **Q4_K_M saves memory, not time.** It is smaller (393 vs 520 MB on disk, 0.86 vs 1.24 GiB peak RAM) but slower (8.34 vs 6.91 s) and slightly less accurate. On ARM, llama.cpp repacks Q8_0 weights for the CPU's int8 matrix instructions (366 MiB repacked, against 104 MiB for Q4_K_M). Repacking is faster but costs RAM. So Q4 is for when RAM is the limit.

Caveats:
- llama.cpp always adds the shrunken whole photo as an extra tile, so size 512 gives 2 tiles there but 1 in Hugging Face. 5 and 7 tiles match.
- Absolute times on this laptop varied up to 2× between sessions (heat and power state). That is why the versions take turns. Compare within a table, not across days or machines.
- The i.MX 95 has six Cortex-A55 cores, far slower than M4 Pro cores, so expect several times longer there. Its NPU path (eIQ) is not tested here.

## MCP server and offline agent (Day 5)
Two local models and no cloud:

| Part | File | What it does |
|---|---|---|
| MCP server | `src/mcp_server.py` | Exposes the fine-tuned Q8 VLM (in llama-server) as 8 tools, one per question type it was trained on, plus `example_frames`. Every result carries that question type's Day 3 test score and the no-image baseline. Photos can only be read from under `data/`, and bad paths or points off the image return a clear tool error. |
| Agent | `src/agent.py` | Qwen3-1.7B Q8 (tool calling, llama-server `--jinja`) chooses tools over MCP and writes the Ahead / Do / Avoid lines. The photo path is bound to the session and filled in by code. Code also adds the Uncertain line and runs a safety check. |

**Photo cache.** The photo is the first thing in every prompt, so llama-server reuses the cached photo for later questions about it. On the CPU (M4 Pro, 6 threads), the first question about a photo takes 3.4 s and each later one 0.05 to 0.10 s. Six questions cost about 3.8 s instead of about 20.

**Agent on 10 test scenes, everything on the CPU:** median 6.0 s per frame (VLM tools 3.8 s, agent LLM 2.2 s). `results/day5/` has one trace per frame with every tool call, answer, timing and safety check, plus DriveLM's reference answers for that photo (the agent never sees them).

```
-> traffic_elements() 3.44s: No, there are no traffic elements in the front view.
-> traffic_signal() 0.05s: None.
-> objects_in_front() 0.10s: There is one pedestrian, one truck, and one sign in front of the ego car.
-> ego_behavior() 0.08s: The ego vehicle is going straight. The ego vehicle is driving fast.
-> safe_actions() 0.09s: Keep going at the same speed, decelerate gradually without braking.
-> dangerous_actions() 0.07s: Accelerate and go ahead, and turn right.
Ahead: There is one pedestrian, one truck, and one sign in front of the ego car. The ego vehicle is going straight
Do: Keep going at the same speed, decelerate gradually without braking
Avoid: Accelerate and go ahead, and turn right
Uncertain (no better than guessing on the test set): objects_in_front, safe_actions
Safety check: no conflicts found
```

What the runs show:
- **Code, not the small LLM, should do the bookkeeping.** In the first version, the LLM did three things wrong:
  - it labelled unreliable answers as certain
  - it wrote an "Avoid" line that came from no tool
  - it dropped "two pedestrians" from the report

  The fixes:
  - code computes each tool's reliability label and the Uncertain line
  - each report line is tied to one tool
  - the fields are parsed wherever the model writes them
  - a safety check runs on every report
- **The safety check flagged 3 of 10 frames.**
  - Two had a red light but "keep going". That advice comes from the VLM's own `safe_actions` answer, which is no better than guessing.
  - In one, the LLM put the dangerous actions under Do and wrote "Avoid: None". Four rules caught it.

  The same first frame run on the Mac GPU instead of the CPU produced the swap too: small numeric differences between backends are enough to change a 1.7B model's output. That is one reason the check is code.

  It does not catch everything: in an earlier run, the LLM wrote "straight signal" when the signal tool said "None."
- **The LLM called the same 6 tools in the same order on every frame.** For this fixed report, a scripted pipeline would do the same work without the LLM's 2.2 s or its mistakes. An LLM agent pays off for open questions, where the tools to call are not known in advance.
- The advice comes from a 500M model trained on DriveLM text, with known weak spots: speed from one frame, and safe actions that match the most common answer. This is a demo of the edge agent pattern, not a driving function.

The server works with any MCP client. For example, with Claude Code, add a `.mcp.json` in the project root:
```json
{"mcpServers": {"drive-vlm": {"command": ".venv/bin/python", "args": ["src/mcp_server.py", "--cpu"]}}}
```

## Layout
```
src/prepare_data.py     DriveLM → train/val/test JSONL (scene-level split)
src/train_lora.py       LoRA fine-tuning (language-model attention only) with validation loss
src/predict.py          Answer a split with base or base + LoRA (batched, resumable, optional gray picture)
src/score.py            Score per question group, with a no-image baseline and paired differences
src/merge_lora.py       Fold the LoRA adapter into the weights for GGUF conversion
src/predict_gguf.py     Same as predict.py, but GGUF files through llama-server
src/bench_gguf.py       CPU latency split, peak RAM and size per GGUF config (llama-mtmd-cli)
src/mcp_server.py       MCP server: the fine-tuned VLM as tools (llama-server, photo cache, test scores per tool)
src/agent.py            Offline agent: Qwen3-1.7B picks tools over MCP, writes a report; code adds a safety check
src/smoke_test.py       Answer N questions with the base model or base + LoRA adapter, time it
src/mini_vlm.py         SmolVLM-500M architecture from scratch (learning only, random weights)
scripts/setup_env.sh    Install Python deps (Colab / RunPod)
scripts/llamacpp_baseline.sh  Build llama.cpp (CPU), run GGUF baseline, record latency + peak RSS
notebooks/day1_setup.ipynb    Colab: setup → data → smoke test
notebooks/day2_lora.ipynb     Colab: overfit check → LoRA run → before/after answers
docs/nxp_notes.md       NXP edge AI talking points
```

## Plan
- [x] Day 1 — scope, env, data, baseline
- [x] Day 2 — LoRA fine-tune (val loss 2.60 → 0.56)
- [x] Day 3 — evaluation: 0.20 → 0.59 (no-image baseline 0.54; gray picture 0.44)
- [x] Day 4 — quantize + edge benchmark: Q8 keeps F16 accuracy at 520 MB; 2 tiles = 1.8 s per answer on CPU
- [x] Day 5 — MCP server + offline agent: 6.0 s per frame on CPU; the photo cache makes follow-up questions 0.1 s
- [ ] Day 6 — polish, demo GIF, apply
