"""Load a VLM, answer N questions from a JSONL split, report latency.

Usage:
    python src/smoke_test.py --model HuggingFaceTB/SmolVLM-500M-Instruct --data data/processed/val.jsonl --n 5
"""
import argparse
import json
import time

import torch
from PIL import Image
from transformers import AutoProcessor

try:
    from transformers import AutoModelForImageTextToText as AutoVLM
except ImportError:  # older transformers
    from transformers import AutoModelForVision2Seq as AutoVLM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolVLM-500M-Instruct")
    ap.add_argument("--data", default="data/processed/val.jsonl")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoVLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
    print(f"{args.model} on {device} | params={sum(p.numel() for p in model.parameters())/1e6:.0f}M")

    rows = [json.loads(l) for l, _ in zip(open(args.data), range(args.n))]
    lat, toks = [], []
    for r in rows:
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": r["question"]}]}]
        prompt = processor.apply_chat_template(msgs, add_generation_prompt=True)
        inputs = processor(text=prompt, images=[Image.open(r["image"]).convert("RGB")],
                           return_tensors="pt").to(device)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        if device == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        new = out[0, inputs["input_ids"].shape[1]:]
        lat.append(dt)
        toks.append(len(new))
        print(f"\n[{r['category']}] Q: {r['question']}\n  GT: {r['answer']}\n  PR: "
              f"{processor.decode(new, skip_special_tokens=True).strip()}\n  {dt:.2f}s, {len(new)} tok")

    print(f"\nmean latency {sum(lat)/len(lat):.2f}s | mean tok/s {sum(toks)/sum(lat):.1f}")
    if device == "cuda":
        print(f"peak GPU mem {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")


if __name__ == "__main__":
    main()
