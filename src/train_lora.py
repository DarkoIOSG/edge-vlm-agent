"""LoRA fine-tuning of SmolVLM-500M on the DriveLM JSONL files.

Only small LoRA matrices in the language model's attention are trained; the vision
encoder, connector and all original weights stay frozen.

Usage:
    # sanity check: can it memorize 8 rows? loss should fall close to 0
    python src/train_lora.py --max-train 8 --eval-file data/processed/train.jsonl --eval-rows 8 \
        --epochs 15 --batch-size 4 --accum 1 --lr 1e-3 --dropout 0 --evals-per-epoch 1 --out outputs/overfit
    # real run (~56 min on an M4 Pro with 24 GB; batch 2 x accum 4 = 8 rows per update)
    python src/train_lora.py --max-train 2000 --epochs 2 --out outputs/lora
"""
import argparse
import contextlib
import json
import math
import os
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from torch.utils.data import DataLoader
from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup

TARGETS = r".*text_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"
END = "<end_of_utterance>"


def load_rows(path, limit, seed):
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    if limit and limit < len(rows):
        rows = random.Random(seed).sample(rows, limit)
    return rows


class Collator:
    """Turns rows into a batch whose labels cover the answer only."""

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, rows):
        texts, images, answer_lens = [], [], []
        for r in rows:
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": r["question"]}]}]
            prompt = self.processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            answer = f" {r['answer']}{END}"
            texts.append(prompt + answer)
            images.append([Image.open(r["image"]).convert("RGB")])
            answer_lens.append(len(self.processor.tokenizer(answer, add_special_tokens=False).input_ids))
        batch = self.processor(text=texts, images=images, padding=True, return_tensors="pt")
        labels = torch.full_like(batch["input_ids"], -100)  # -100 = ignored by the loss
        for i, n in enumerate(answer_lens):
            end = int(batch["attention_mask"][i].sum())     # padding is on the right
            labels[i, end - n:end] = batch["input_ids"][i, end - n:end]
        batch["labels"] = labels
        return batch


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def pick_amp(device):
    """bfloat16 where the GPU supports it natively (L4, A100), float16 on T4, off elsewhere."""
    if device != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


def autocast(device, amp):
    return torch.autocast(device, dtype=amp) if amp else contextlib.nullcontext()


@torch.no_grad()
def evaluate(model, loader, device, amp):
    """Mean loss per answer token."""
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        n = int((batch["labels"][:, 1:] != -100).sum())
        with autocast(device, amp):
            loss = model(**batch, use_cache=False).loss
        total, count = total + loss.item() * n, count + n
    model.train()
    return total / count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolVLM-500M-Instruct")
    ap.add_argument("--train-file", default="data/processed/train.jsonl")
    ap.add_argument("--eval-file", default="data/processed/val.jsonl")
    ap.add_argument("--out", default="outputs/lora")
    ap.add_argument("--max-train", type=int, default=2000, help="0 = all rows")
    ap.add_argument("--eval-rows", type=int, default=200, help="0 = all rows")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=2, help="4 needed ~22 GB on a Mac and swapped")
    ap.add_argument("--accum", type=int, default=4, help="batches per weight update")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--longest-edge", type=int, default=1536)
    ap.add_argument("--evals-per-epoch", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device()
    amp = pick_amp(device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(args.model)
    processor.image_processor.size = {"longest_edge": args.longest_edge}
    processor.tokenizer.padding_side = "right"

    model = AutoModelForImageTextToText.from_pretrained(args.model).float()
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
        target_modules=TARGETS, task_type="CAUSAL_LM")).to(device)
    print(f"device={device} amp={amp}")
    model.print_trainable_parameters()

    train_rows = load_rows(args.train_file, args.max_train, args.seed)
    eval_rows = load_rows(args.eval_file, args.eval_rows, args.seed)
    collate = Collator(processor)
    train = DataLoader(train_rows, args.batch_size, shuffle=True, collate_fn=collate, num_workers=args.workers)
    val = DataLoader(eval_rows, args.batch_size, collate_fn=collate, num_workers=args.workers)

    first = collate(train_rows[:1])
    shown = processor.tokenizer.decode(first["labels"][0][first["labels"][0] != -100])
    print(f"rows: train={len(train_rows)} eval={len(eval_rows)} | tiles per photo={first['pixel_values'].shape[1]} "
          f"| tokens in first row={first['input_ids'].shape[1]}")
    print(f"first answer the model learns: {shown!r}")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    updates = math.ceil(len(train) / args.accum) * args.epochs
    sched = get_cosine_schedule_with_warmup(opt, max(1, updates // 20), updates)
    scaler = torch.amp.GradScaler("cuda", enabled=amp == torch.float16)
    eval_every = max(1, math.ceil(len(train) / args.evals_per_epoch))

    base = best = evaluate(model, val, device, amp)
    history = [{"batch": 0, "val_loss": base}]
    print(f"before training: val_loss={base:.4f}")
    # Always leave a loadable adapter, even if no evaluation improves on the base model.
    model.save_pretrained(out)
    processor.save_pretrained(out)

    model.train()
    start, seen, recent = time.time(), 0, []
    for epoch in range(args.epochs):
        for i, batch in enumerate(train):
            batch = batch.to(device)
            group = min(args.accum, len(train) - i // args.accum * args.accum)  # last group may be smaller
            with autocast(device, amp):
                loss = model(**batch, use_cache=False).loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss is {loss.item()} at epoch {epoch + 1}, batch {i + 1}: lower --lr")
            scaler.scale(loss / group).backward()
            recent.append(loss.item())
            seen += 1
            if (i + 1) % args.accum == 0 or i + 1 == len(train):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            if seen % 20 == 0:
                left = (len(train) * args.epochs - seen) * (time.time() - start) / seen / 60
                print(f"epoch {epoch + 1} batch {i + 1}/{len(train)} train_loss={sum(recent[-20:]) / len(recent[-20:]):.4f} "
                      f"lr={sched.get_last_lr()[0]:.1e} ~{left:.1f} min left", flush=True)
            if (i + 1) % eval_every == 0 or i + 1 == len(train):
                v = evaluate(model, val, device, amp)
                history.append({"batch": seen, "val_loss": v, "train_loss": sum(recent) / len(recent)})
                recent = []
                note = ""
                if v < best:
                    best, note = v, " (best so far, saved)"
                    model.save_pretrained(out)
                print(f"epoch {epoch + 1} batch {i + 1}: val_loss={v:.4f}{note}", flush=True)

    result = {"args": vars(args), "device": device, "amp": str(amp), "minutes": round((time.time() - start) / 60, 2),
              "base_val_loss": base, "best_val_loss": best, "history": history}
    if device == "cuda":
        result["peak_gpu_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    print(f"done in {result['minutes']} min | val_loss {base:.4f} -> {best:.4f} | saved to {out}")


if __name__ == "__main__":
    main()
