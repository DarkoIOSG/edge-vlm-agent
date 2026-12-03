"""Answer a JSONL split with GGUF files through llama-server; same output format as predict.py.

The prompt text comes from the Hugging Face chat template (image first, no space after "User:"),
so the only differences from predict.py are the GGUF weights and llama.cpp's image preprocessing.
Answers are written as they arrive, so a stopped run continues where it left off.

Usage:
    python src/predict_gguf.py --model outputs/gguf/ft-q8_0.gguf --mmproj outputs/gguf/mmproj-q8_0.gguf \
        --out results/day4/ft-q8_0.jsonl
"""
import argparse
import base64
import json
import os
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from transformers import AutoProcessor

MARKER = "<__media__>"  # placeholder for the image in a raw prompt; the server picks a random one unless pinned


def post(url, payload):
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.load(resp)


def wait_ready(url, proc, log, timeout=180):
    start = time.time()
    while time.time() - start < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited, see {log}")
        try:
            with urllib.request.urlopen(url + "/health", timeout=2) as resp:
                if resp.status == 200:
                    return
        except OSError:
            pass
        time.sleep(1)
    raise RuntimeError(f"llama-server not ready after {timeout} s, see {log}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="language model GGUF")
    ap.add_argument("--mmproj", required=True, help="vision encoder + connector GGUF")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="data/processed/test.jsonl")
    ap.add_argument("--limit", type=int, default=0, help="0 = all rows")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--parallel", type=int, default=4, help="requests in flight (server slots)")
    ap.add_argument("--server", default="llama.cpp/build-metal/bin/llama-server")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--template-from", default="HuggingFaceTB/SmolVLM-500M-Instruct",
                    help="where the chat template is read from")
    args = ap.parse_args()

    processor = AutoProcessor.from_pretrained(args.template_from)
    rows = [json.loads(line) for line in open(args.data)]
    if args.limit:
        rows = rows[:args.limit]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["id"] for line in open(out)} if out.exists() else set()
    todo = [r for r in rows if r["id"] not in done]

    def prompt(question):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        text = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return text.replace("<image>", MARKER)

    log = out.with_suffix(".server.log")
    url = f"http://127.0.0.1:{args.port}"
    cmd = [args.server, "-m", args.model, "--mmproj", args.mmproj, "--port", str(args.port),
           "-np", str(args.parallel), "-c", str(2048 * args.parallel), "--no-webui"]
    env = {**os.environ, "LLAMA_MEDIA_MARKER": MARKER}
    proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)
    try:
        wait_ready(url, proc, log)
        print(f"{Path(args.model).name} + {Path(args.mmproj).name} | {len(done)} done, {len(todo)} to go", flush=True)

        def answer(r):
            image = base64.b64encode(Path(r["image"]).read_bytes()).decode()
            t0 = time.time()
            res = post(url + "/completion", {
                "prompt": {"prompt_string": prompt(r["question"]), "multimodal_data": [image]},
                "n_predict": args.max_new_tokens, "temperature": 0, "cache_prompt": False,
                "stop": ["<end_of_utterance>"]})
            return r, res["content"].strip(), time.time() - t0

        start = time.time()
        with open(out, "a") as f, ThreadPoolExecutor(args.parallel) as pool:
            for n, fut in enumerate(as_completed(pool.submit(answer, r) for r in todo), 1):
                r, text, sec = fut.result()
                f.write(json.dumps({"id": r["id"], "pred": text, "sec": round(sec, 3)}) + "\n")
                f.flush()
                if n % 100 == 0 or n == len(todo):
                    left = (len(todo) - n) * (time.time() - start) / n / 60
                    print(f"{n}/{len(todo)} ~{left:.1f} min left", flush=True)
    finally:
        proc.terminate()
        proc.wait()


if __name__ == "__main__":
    main()
