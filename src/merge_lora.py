"""Merge the LoRA adapter into SmolVLM and save one ordinary Hugging Face folder for GGUF conversion.

Every adapted matrix becomes W' = W + (alpha / r) * B @ A, so the result needs no peft and no extra
compute at inference. Without --adapter it saves the base model the same way, so both models go
through the same conversion.

Usage:
    python src/merge_lora.py --adapter outputs/lora --out outputs/merged
    python src/merge_lora.py --out outputs/base_hf
"""
import argparse

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolVLM-500M-Instruct")
    ap.add_argument("--adapter", help="LoRA folder from train_lora.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--longest-edge", type=int, default=1536,
                    help="saved in the processor config; the GGUF converter copies it (1536 = 7 tiles)")
    args = ap.parse_args()

    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.float32)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    processor = AutoProcessor.from_pretrained(args.model)
    processor.image_processor.size = {"longest_edge": args.longest_edge}
    model.save_pretrained(args.out)
    processor.save_pretrained(args.out)
    print(f"saved {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters to {args.out}")


if __name__ == "__main__":
    main()
