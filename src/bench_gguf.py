"""Time GGUF configs on the CPU with llama-mtmd-cli: where each answer's time goes, peak RAM and size.

Every config answers the same photos and questions with the same thread count, one process per photo,
so peak RAM is measured per run. Configs take turns photo by photo, so if the machine slows down
(heat, other apps) every config is affected equally. Times come from llama.cpp's own log (-lv 4), as medians over photos:
  encode   vision encoder over all tiles (sum of "mtmd batch encoding done in X ms")
  prefill  language model reading image tokens + question ("prompt eval time" minus encode:
           llama.cpp's prompt eval time includes the image encoding)
  write    language model writing the answer ("eval time"), reported as tokens per second
  answer   encode + prefill + write; wall = whole process including model loading

Usage:
    python src/bench_gguf.py ft-q8_0+mmproj-q8_0 ft-q4_k_m+mmproj-q8_0 --photos 10 --threads 6
"""
import argparse
import json
import platform
import re
import statistics
import subprocess
import time
from pathlib import Path

ENCODE = re.compile(r"(?:mtmd batch encoding done|image slice encoded) in (\d+) ms")
PREFILL = re.compile(r"prompt eval time =\s+([\d.]+) ms /\s+(\d+) tokens")
WRITE = re.compile(r"llama_perf_context_print:\s+eval time =\s+([\d.]+) ms /\s+(\d+) runs")
RSS_MAC = re.compile(r"(\d+)\s+maximum resident set size")
RSS_LINUX = re.compile(r"Maximum resident set size \(kbytes\): (\d+)")


def run_one(cli, lm, mmproj, image, question, threads, max_new):
    mac = platform.system() == "Darwin"
    cmd = ["/usr/bin/time", "-l" if mac else "-v", cli, "-m", lm, "--mmproj", mmproj, "--image", image,
           "-p", question, "--temp", "0", "-n", str(max_new), "-t", str(threads), "-lv", "4"]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    log = res.stdout + res.stderr
    if res.returncode != 0 or not PREFILL.search(log):
        raise RuntimeError(f"llama-mtmd-cli failed ({res.returncode}):\n{log[-2000:]}")
    encode = [int(x) for x in ENCODE.findall(log)]
    prefill_ms, prefill_tokens = PREFILL.search(log).groups()
    write_ms, write_tokens = WRITE.search(log).groups()
    rss = int(RSS_MAC.search(log).group(1)) / 2**30 if mac else int(RSS_LINUX.search(log).group(1)) / 2**20
    return {"tiles": len(encode), "encode_s": sum(encode) / 1000,
            "prefill_s": (float(prefill_ms) - sum(encode)) / 1000,
            "prefill_tokens": int(prefill_tokens), "write_s": float(write_ms) / 1000,
            "write_tokens": int(write_tokens), "wall_s": wall, "peak_gib": rss}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+", help="LM+MMPROJ file stems in --gguf-dir, e.g. ft-q8_0+mmproj-q8_0")
    ap.add_argument("--gguf-dir", default="outputs/gguf")
    ap.add_argument("--cli", default="llama.cpp/build-cpu/bin/llama-mtmd-cli")
    ap.add_argument("--data", default="data/processed/test.jsonl")
    ap.add_argument("--photos", type=int, default=10, help="first N distinct photos of the split")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--json", help="also write all runs to this file")
    args = ap.parse_args()

    rows, seen = [], set()
    for r in map(json.loads, open(args.data)):
        if r["image"] not in seen:
            seen.add(r["image"])
            rows.append(r)
        if len(rows) == args.photos:
            break

    cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() \
        if platform.system() == "Darwin" else platform.processor()
    print(f"CPU: {cpu} | threads: {args.threads} | photos: {len(rows)} | {Path(args.cli).name}\n")
    files = {c: (f"{args.gguf_dir}/{c.split('+')[0]}.gguf", f"{args.gguf_dir}/{c.split('+')[1]}.gguf") for c in args.configs}
    all_runs = {c: [] for c in args.configs}
    for n, r in enumerate(rows, 1):
        for config, (lm, mm) in files.items():
            all_runs[config].append(run_one(args.cli, lm, mm, r["image"], r["question"], args.threads, args.max_new_tokens))
        print(f"photo {n}/{len(rows)} done", flush=True)

    print("\n| Config | Size MB | Tiles | Encode s | Prefill s | Write tok/s | Answer s | Wall s | Peak RAM GiB |")
    print("|---|---|---|---|---|---|---|---|---|")
    results = {"cpu": cpu, "threads": args.threads, "photos": len(rows), "configs": {}}
    for config, (lm, mm) in files.items():
        size = (Path(lm).stat().st_size + Path(mm).stat().st_size) / 2**20
        runs = all_runs[config]

        def med(key):
            return statistics.median(x[key] for x in runs)

        tok_s = sum(x["write_tokens"] for x in runs) / sum(x["write_s"] for x in runs)
        answer = statistics.median(x["encode_s"] + x["prefill_s"] + x["write_s"] for x in runs)
        peak = max(x["peak_gib"] for x in runs)
        print(f"| {config} | {size:.0f} | {med('tiles'):.0f} | {med('encode_s'):.2f} | {med('prefill_s'):.2f} | "
              f"{tok_s:.1f} | {answer:.2f} | {med('wall_s'):.2f} | {peak:.2f} |", flush=True)
        results["configs"][config] = {"size_mb": round(size), "answer_s": round(answer, 3), "write_tok_s": round(tok_s, 1),
                                      "peak_gib": round(peak, 3), "runs": runs}
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
