"""Answer every question in a JSONL split and save the answers for score.py.

Each answer is written as soon as its batch finishes ({"id", "pred", "sec"}), so a stopped
run continues where it left off when started again with the same --out.

Usage:
    python src/predict.py --out results/day3/base.jsonl
    python src/predict.py --out results/day3/lora.jsonl --adapter outputs/lora
    # does it use the photo? same questions with a plain gray picture of the same size
    python src/predict.py --out results/day3/lora_gray.jsonl --adapter outputs/lora --gray-image
"""
import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolVLM-500M-Instruct")
    ap.add_argument("--adapter", help="LoRA folder from train_lora.py; merged into the weights")
    ap.add_argument("--data", default="data/processed/test.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="0 = all rows")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=64, help="longest reference answer is ~35 tokens")
    ap.add_argument("--longest-edge", type=int, default=1536, help="1536 = 7 tiles, as in training")
    ap.add_argument("--device", default=pick_device())
    ap.add_argument("--gray-image", action="store_true", help="replace each photo with plain gray (same size)")
    args = ap.parse_args()

    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(args.model)
    processor.image_processor.size = {"longest_edge": args.longest_edge}
    processor.tokenizer.padding_side = "left"  # batched generation: every prompt ends at the last position
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=dtype)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()  # W + (alpha/r)·B·A
    model = model.to(args.device).eval()

    rows = [json.loads(line) for line in open(args.data)]
    if args.limit:
        rows = rows[:args.limit]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["id"] for line in open(out)} if out.exists() else set()
    todo = [r for r in rows if r["id"] not in done]
    print(f"device={args.device} adapter={args.adapter} | {len(done)} done, {len(todo)} to go", flush=True)

    start = time.time()
    with open(out, "a") as f:
        for i in range(0, len(todo), args.batch_size):
            batch = todo[i:i + args.batch_size]
            prompts = [processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": r["question"]}]}],
                add_generation_prompt=True) for r in batch]
            images = [[Image.open(r["image"]).convert("RGB")] for r in batch]
            if args.gray_image:
                images = [[Image.new("RGB", im[0].size, (128, 128, 128))] for im in images]
            inputs = processor(text=prompts, images=images, padding=True, return_tensors="pt").to(args.device)
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
            t0 = time.time()
            with torch.no_grad():
                gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            sec = (time.time() - t0) / len(batch)
            answers = processor.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            for r, a in zip(batch, answers):
                f.write(json.dumps({"id": r["id"], "pred": a.strip(), "sec": round(sec, 3)}) + "\n")
            f.flush()
            n = i + len(batch)
            if n % (args.batch_size * 10) == 0 or n == len(todo):
                left = (len(todo) - n) * (time.time() - start) / n / 60
                print(f"{n}/{len(todo)} ~{left:.1f} min left", flush=True)


if __name__ == "__main__":
    main()
