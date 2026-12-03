# edge-vlm-agent

An offline driving-scene assistant for edge hardware, with every step measured:
1. Fine-tune a 500M vision-language model (SmolVLM) on DriveLM driving-scene questions.
2. Check it against a no-image baseline.
3. Quantize it with llama.cpp and benchmark it on a CPU.
4. Serve it as MCP tools to a small local agent, with a safety check written in code.

At run time, nothing leaves the device.

![Agent demo: the agent asks the fine-tuned VLM six questions about one camera frame, writes a report, and the safety check flags a red light paired with "keep going"](docs/demo.gif)

## Results at a glance
| | Base, Q8 | Fine-tuned, F16 | Fine-tuned, Q8 | Fine-tuned, Q8, 2 tiles |
|---|---|---|---|---|
| Test score (1,600 test rows) | 0.19 | 0.59 | **0.59** | 0.57 |
| CPU seconds per answer | 6.94 | 15.43 | 6.91 | **1.79** |
| Peak RAM | 1.24 GiB | 1.37 GiB | 1.24 GiB | 1.21 GiB |
| Size on disk (language model + vision) | 520 MB | 973 MB | 520 MB | 520 MB |

- **Fine-tuning:** LoRA on 0.64% of the weights, 56 minutes on a laptop. The score goes from 0.20 to 0.59 on 1,600 questions from 69 scenes never used in training.
- **Honest baselines:** always giving the most common training answer, without looking at the photo, scores 0.54. The fine-tuned model beats it by +0.043 ± 0.018. Replacing the photo with plain gray drops its score to 0.44, so it does use the image.
- **Quantization:** Q8 keeps full accuracy at 520 MB. Q4 saves RAM but is slower on ARM.
- **Where the time goes:** the vision encoder takes 76–94% of each answer on the CPU. Using 2 tiles instead of 7 is 3.9× faster for −0.013 score.
- **Agent:** 6.0 s per frame on the CPU, with 6 tool calls. A photo cache makes each follow-up question 0.08 s.
- **Safety:** a rule-based check in code flagged 3 of 10 agent reports. Two paired a red light with "keep going"; in one, the agent advised actions a tool had called dangerous.

CPU numbers are medians over 20 test photos. They come from llama.cpp built for the CPU only (no Metal, no Accelerate), with 6 threads on an Apple M4 Pro. They are relative numbers, not i.MX 95 figures. An early baseline on 2 Colab Xeon threads took 53.2 s per answer.

## How it works
```mermaid
flowchart LR
    cam[Front camera frame] --> agent
    subgraph device [On the device, no cloud]
        agent["Agent: Qwen3-1.7B Q8<br/>src/agent.py"] -- "MCP tool call" --> mcp["MCP server<br/>src/mcp_server.py"]
        mcp -- "question + photo" --> vlm["llama-server<br/>fine-tuned SmolVLM-500M Q8<br/>photo cache"]
        vlm -- answer --> mcp
        mcp -- "answer + test score + no-image score" --> agent
        agent --> check["Safety check<br/>rules in code"]
    end
    check --> report["Ahead / Do / Avoid / Uncertain<br/>+ warnings"]
```

The model is built offline with this pipeline:
1. `prepare_data.py` builds the train/val/test splits.
2. `train_lora.py` fine-tunes the model.
3. `predict.py` and `score.py` evaluate it.
4. `merge_lora.py` folds the LoRA weights into the model.
5. llama.cpp converts the model to GGUF and quantizes it.
6. `predict_gguf.py` and `bench_gguf.py` measure the quantized model's accuracy and speed.

## Model and data
- **Model:** `HuggingFaceTB/SmolVLM-500M-Instruct`, 507M parameters. It has a SigLIP vision encoder (86M), a pixel-shuffle connector, and a 32-layer language model (360M). This fits an edge budget, and llama.cpp supports it. NXP positions the i.MX 95 (6× Cortex-A55 plus a ~2 TOPS eIQ Neutron NPU) for LLMs under ~4B parameters; a VLM adds image-encoder cost on top of that, so this project starts at 500M.
- **Data:** DriveLM-nuScenes v1.1. It is gated on Hugging Face as `OpenDriveLab/DriveLM`, so accept the terms first.
  - Front camera only, with perception, planning and behavior questions. Questions about other cameras or off-view directions (e.g. "back right") are dropped, as are bounding-box and open "comment" questions.
  - Object positions are given in percent of image width and height.
  - The data is **split by scene, not by frame**, so adjacent frames cannot leak between train and test. That gives 13,032 train / 1,656 val / 1,600 test rows.

## Fine-tuning
LoRA on the language model's attention (q/k/v/o in all 32 layers). The vision encoder, connector and original weights stay frozen.

| Setting | Value |
|---|---|
| Trainable parameters | 3.28M of 507M (0.64%); adapter 13 MB |
| LoRA | rank 16, alpha 32, dropout 0.05 |
| Data | 2,000 train rows × 2 epochs; loss on answer tokens only |
| Batch | 2 × 4 accumulation = 8 rows per update, 500 updates |
| Optimizer | AdamW 2e-4, 5% warmup, cosine decay, gradient clip 1.0 |
| Image | longest edge 1536, giving 7 tiles (the same as llama.cpp later) |
| Hardware | Apple M4 Pro, 24 GB, MPS, fp32: 56 min |

Validation loss: 200 rows from scenes not used in training, mean per answer token.

| | Before | Epoch 1, mid | Epoch 1, end | Epoch 2, mid | Epoch 2, end |
|---|---|---|---|---|---|
| Val loss | 2.60 | 0.80 | 0.62 | 0.57 | **0.56** |
| Train loss | | 1.30 | 0.55 | 0.44 | 0.40 |

Before the real run, the same script memorized 8 rows (loss 1.99 → 0.003). That checks the answer-only label mask and the training loop. Batch 4 needed ~22 GB on the 24 GB Mac and swapped (about 3× slower); batch 2 × accum 4 keeps 8 rows per update.

## Evaluation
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
- **The fine-tuned model beats the no-image baseline, but only a little:** +0.043 ± 0.018 per row (paired). The gain comes from questions that need the photo: yes/no 0.65 → 0.75, "any traffic element in front?" 0.49 → 0.65, object descriptions 0.06 → 0.19, and ego speed 0.10 → 0.25. Where one answer dominates (target action, collision probability, safe actions), it gives the same answer as the baseline.
- **It does look at the photo.** With a gray picture, 51% of its answers change and the score drops by 0.150 ± 0.021. The gray answers fit an empty picture: "No." to parked cars, "No" to traffic elements, "White." for object descriptions.
- **Speed from one frame is the weakest part (0.25).** A still photo shows clues, such as a red light or a queue of cars, but not motion.

## Quantization and CPU benchmark
1. `merge_lora.py` folds the adapter into the weights: W + (α/r)·B·A.
2. llama.cpp's `convert_hf_to_gguf.py` writes the language model and the vision encoder + connector (the "mmproj" file) as separate GGUF files.
3. `llama-quantize` makes the Q8_0 and Q4_K_M versions.

Base and fine-tuned share one vision file, because LoRA only changed the language model. The vision file stores the image size, so it uses the same 7 tiles as training.

Checks before trusting the numbers:
- The merged model gives the same answers as base + adapter: 32 of 32.
- GGUF F16 gives the same answers as PyTorch on 1,592 of 1,600 rows, with the same score. `predict_gguf.py` sends llama-server exactly the Hugging Face prompt, because llama.cpp's own chat template adds a space after "User:".

Accuracy on the 1,600 test rows. "vs F16" is each version's score minus the F16 score, row by row.

| Version | Language model | Vision | Tiles | Score | vs F16 (paired) | Same answers as F16 |
|---|---|---|---|---|---|---|
| Fine-tuned F16 | F16 | F16 | 7 | 0.59 | | |
| Fine-tuned Q8, F16 vision | Q8_0 | F16 | 7 | 0.59 | +0.001 ± 0.005 | 96% |
| Fine-tuned Q8 | Q8_0 | Q8_0 | 7 | 0.59 | +0.003 ± 0.005 | 96% |
| Fine-tuned Q4_K_M | Q4_K_M | Q8_0 | 7 | 0.57 | −0.012 ± 0.012 | 76% |
| Fine-tuned Q8, 5 tiles | Q8_0 | Q8_0 | 5 | 0.58 | −0.005 ± 0.008 | 90% |
| Fine-tuned Q8, 2 tiles | Q8_0 | Q8_0 | 2 | 0.57 | −0.013 ± 0.012 | 81% |
| Base Q8 | Q8_0 | Q8_0 | 7 | 0.19 | | |

Speed and memory: `bench_gguf.py` runs `llama-mtmd-cli` (CPU-only build, 6 threads) on 20 test photos, one process per photo, with the versions taking turns photo by photo. Encode is the vision encoder. Prefill is the language model reading the image tokens and the question. Answer is encode + prefill + writing.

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
- **Quantizing the vision encoder to Q8 halves its time** (12.3 → 6.2 s), with no measurable accuracy cost.
- **Q8_0 is the right choice for the language model.** It matches F16 accuracy and its prefill is 4× faster on this CPU.
- **Q4_K_M saves memory, not time.** It is smaller (393 vs 520 MB on disk, 0.86 vs 1.24 GiB peak RAM) but slower (8.34 vs 6.91 s) and slightly less accurate. On ARM, llama.cpp repacks Q8_0 weights for the CPU's int8 matrix instructions (366 MiB repacked, against 104 MiB for Q4_K_M). Repacking is faster but costs RAM. So Q4 is for when RAM is the limit.

Caveats:
- llama.cpp always adds the shrunken whole photo as an extra tile, so size 512 gives 2 tiles there but 1 in Hugging Face. 5 and 7 tiles match.
- Absolute times on this laptop varied up to 2× between sessions (heat and power state). That is why the versions take turns. Compare within a table, not across days or machines.

## MCP server and offline agent
| Part | File | What it does |
|---|---|---|
| MCP server | `src/mcp_server.py` | Exposes the fine-tuned Q8 VLM (in llama-server) as 8 tools, one per question type it was trained on, plus `example_frames`. Every result carries that question type's test score and the no-image baseline. Photos can only be read from under `data/`, and bad paths or points off the image return a clear tool error. |
| Agent | `src/agent.py` | Qwen3-1.7B Q8 (tool calling, llama-server `--jinja`) chooses tools over MCP and writes the Ahead / Do / Avoid lines. The photo path is bound to the session and filled in by code. Code also adds the Uncertain line and runs a safety check. |

**Photo cache.** The photo is the first thing in every prompt, so llama-server reuses the cached photo for later questions about it. On the CPU, the first question about a photo takes 3.4 s and each later one 0.05 to 0.10 s. Six questions cost about 3.8 s instead of about 20.

**Agent on 10 test scenes, everything on the CPU:** median 6.0 s per frame (VLM tools 3.8 s, agent LLM 2.2 s). `results/day5/` has one trace per frame with every tool call, answer, timing and safety check, plus DriveLM's reference answers for that photo (the agent never sees them).

What the runs show:
- **Code, not the small LLM, should do the bookkeeping.** In the first version, the LLM did three things wrong:
  - it labelled unreliable answers as certain
  - it wrote an "Avoid" line that came from no tool
  - it dropped "two pedestrians" from the report

  Now code computes each tool's reliability label and the Uncertain line, each report line is tied to one tool, and a safety check runs on every report.
- **The safety check flagged 3 of 10 frames.** Two paired a red light with "keep going". That advice comes from the VLM's own `safe_actions` answer, which is no better than guessing. In the third, the LLM put the dangerous actions under Do. The same frame produced that swap on the Mac GPU but not on the CPU: small numeric differences between backends are enough to change a 1.7B model's output. The check does not catch everything: in one run, the LLM wrote "straight signal" when the signal tool said "None."
- **The LLM called the same 6 tools in the same order on every frame.** For this fixed report, a scripted pipeline would do the same work without the LLM's 2.2 s or its mistakes. An LLM agent pays off for open questions, where the tools to call are not known in advance.

The server works with any MCP client. For example, with Claude Code, add a `.mcp.json` in the project root:
```json
{"mcpServers": {"drive-vlm": {"command": ".venv/bin/python", "args": ["src/mcp_server.py", "--cpu"]}}}
```

## Limitations and next steps
- **One still frame:** the model cannot see motion, so ego speed scores only 0.25. Next: several frames as input.
- **Answer priors:** DriveLM questions often have one dominant answer, and the gain over the no-image baseline is +0.043. Next:
  - train on all 13,032 rows instead of 2,000
  - add LoRA on the MLP or connector
  - try Qwen2.5-VL-3B as an accuracy upper bound
- **Scoring:** exact match and word F1 under-credit paraphrases. An LLM judge would be fairer to the base model.
- **Hardware:** these numbers come from an M4 Pro CPU, not an i.MX 95. The i.MX 95's six Cortex-A55 cores are much slower, and its NPU path (eIQ Neutron) is not tested. Next: run on an i.MX 95 board and move the vision encoder, which takes most of the time, to the NPU.
- **Agent:** it was evaluated on 10 frames, and the safety check is a handful of rules, not a safety case. The advice comes from a 500M model trained on DriveLM text. This is a demo of the edge agent pattern, not a driving function.

## Reproduce
Python 3.12, an Apple Silicon Mac or a CUDA GPU, about 15 GB of disk space.
```bash
# 1. Python deps and llama.cpp (CPU-only build; add a default build for Metal or CUDA)
bash scripts/setup_env.sh
git clone --depth 1 https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build-cpu -DGGML_METAL=OFF -DGGML_BLAS=OFF -DLLAMA_CURL=OFF
cmake --build llama.cpp/build-cpu -j 8 --target llama-mtmd-cli llama-quantize llama-server

# 2. Data: accept the DriveLM terms on Hugging Face, log in, then
python -c "from huggingface_hub import hf_hub_download as d; [d('OpenDriveLab/DriveLM', f, repo_type='dataset', local_dir='data') for f in ('v1_1_train_nus.json', 'drivelm_nus_imgs_train.zip')]"
unzip -q data/drivelm_nus_imgs_train.zip -d data/drivelm_imgs
python src/prepare_data.py --qa data/v1_1_train_nus.json --images data/drivelm_imgs --out data/processed --max-per-frame 4

# 3. Fine-tune and evaluate
python src/train_lora.py --max-train 2000 --epochs 2 --out outputs/lora
python src/predict.py --out results/day3/lora.jsonl --adapter outputs/lora
python src/score.py fine-tuned=results/day3/lora.jsonl

# 4. Merge, convert, quantize, measure
python src/merge_lora.py --adapter outputs/lora --out outputs/merged
python llama.cpp/convert_hf_to_gguf.py outputs/merged --outtype f16 --outfile outputs/gguf/ft-f16.gguf
python llama.cpp/convert_hf_to_gguf.py outputs/merged --mmproj --outtype q8_0 --outfile outputs/gguf/mmproj-q8_0.gguf
llama.cpp/build-cpu/bin/llama-quantize outputs/gguf/ft-f16.gguf outputs/gguf/ft-q8_0.gguf Q8_0
# accuracy of the GGUF model: hours on the CPU build, ~13 min on a Metal or CUDA build of llama-server
python src/predict_gguf.py --server llama.cpp/build-cpu/bin/llama-server --model outputs/gguf/ft-q8_0.gguf \
    --mmproj outputs/gguf/mmproj-q8_0.gguf --out results/day4/ft-q8_0+mmproj-q8_0.jsonl
python src/bench_gguf.py ft-q8_0+mmproj-q8_0 --photos 20 --threads 6

# 5. Agent: get Qwen3-1.7B-Q8_0.gguf from Qwen/Qwen3-1.7B-GGUF into outputs/gguf/, then
python src/agent.py --examples 5 --cpu
```
`results/day3` to `results/day5` hold every answer, score and trace behind the tables above, so `score.py` can recheck the numbers without rerunning the models.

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
scripts/setup_env.sh    Install Python deps from requirements.txt
scripts/llamacpp_baseline.sh  Early CPU baseline on Colab (llama.cpp, latency + peak RSS)
scripts/make_demo_gif.py      Render an agent trace as the demo GIF
notebooks/              Colab versions of the setup and LoRA steps
results/                Answers, scores, benchmark and agent traces (ids and model outputs only)
docs/nxp_notes.md       NXP edge AI notes
```

## Build log
Built in five steps between 30 Nov and 3 Dec 2026:
1. Scope, environment, data, CPU baseline
2. LoRA fine-tuning (val loss 2.60 → 0.56)
3. Evaluation: 0.20 → 0.59 (no-image baseline 0.54; gray picture 0.44)
4. Quantization and edge benchmark: Q8 keeps F16 accuracy at 520 MB; 2 tiles = 1.8 s per answer on the CPU
5. MCP server and offline agent: 6.0 s per frame on the CPU; the photo cache makes follow-up questions 0.08 s

## Credits and licenses
- Code in this repo: MIT (see `LICENSE`). It does not cover the dataset, the models or the demo frame below.
- Models: SmolVLM-500M-Instruct (Apache 2.0) and Qwen3-1.7B (Apache 2.0). Inference: llama.cpp (MIT).
- Data: DriveLM annotations and nuScenes images are under their own terms; nuScenes is CC BY-NC-SA 4.0 (non-commercial). This repo does not include the dataset. The files in `results/` hold only question ids and model outputs. The demo GIF shows one nuScenes front-camera frame, credited in the GIF.
