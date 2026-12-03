"""MCP server that exposes the fine-tuned driving VLM as tools. Runs fully offline.

Each tool asks the model one of the question types it was fine-tuned on, about one front-camera
photo. Every result carries that question type's score on the 1,600-row test set (Day 3) next to
the no-image baseline (always giving the most common training answer). A caller can then tell a
useful answer from a guess.

The model runs in llama-server. The photo is the first thing in every prompt, so after the first
question about a photo the server reuses its cache and later questions skip the vision encoder.

Usage: started by an MCP client over stdio, e.g. src/agent.py, or:
    python src/mcp_server.py --cpu
"""
import argparse
import asyncio
import base64
import json
import os
import subprocess
import sys
import time
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

ROOT = Path(__file__).resolve().parent.parent
HINT = " Positions are (x, y) in percent of the image width and height."
MARKER = "<__media__>"  # image placeholder in a raw llama-server prompt
PROMPT = "<|im_start|>User:" + MARKER + "{question}<end_of_utterance>\nAssistant:"  # the training template
IMAGE_TYPES = {".jpg", ".jpeg", ".png"}

# Test-set score of the fine-tuned model vs the no-image baseline, per question type (results/day3/scores.json).
# Metric: yes/no accuracy, exact match, word F1, or behavior with direction and speed both right.
QUESTIONS = {
    "traffic_elements": ("Is there any traffic element in the front view?", 0.65, 0.49, "yes/no accuracy"),
    "traffic_signal": ("What is the traffic signal that the ego vehicle should pay attention to?", 0.78, 0.70,
                       "exact match"),
    "objects_in_front": ("What are objects to the front of the ego car?", 0.74, 0.70, "word F1"),
    "ego_behavior": ("Predict the behavior of the ego vehicle.", 0.17, 0.10,
                     "direction and speed both right (direction alone 0.72 = baseline; speed 0.25 vs 0.10)"),
    "safe_actions": ("In this scenario, what are safe actions to take for the ego vehicle?", 0.54, 0.54, "word F1"),
    "dangerous_actions": ("In this scenario, what are dangerous actions to take for the ego vehicle?", 0.30, 0.20,
                          "word F1"),
    "object_status": ("What is the observed status of object the object at ({x}, {y})?" + HINT, 0.54, 0.46,
                      "exact match"),
    "describe_object": ("What is the visual description of the object at ({x}, {y})?" + HINT, 0.19, 0.06,
                        "exact match"),
}

args = None  # set in main()


def post(url, payload, timeout=300):
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


@asynccontextmanager
async def lifespan(_server):
    """Start llama-server with the VLM for as long as the MCP server runs."""
    build = "build-cpu" if args.cpu else "build-metal"
    log = ROOT / "outputs" / "logs" / "vlm-server.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(ROOT / "llama.cpp" / build / "bin" / "llama-server"), "-m", args.model, "--mmproj", args.mmproj,
           "--port", str(args.port), "-np", "1", "-c", "4096", "-t", str(args.threads), "--no-webui"]
    env = {**os.environ, "LLAMA_MEDIA_MARKER": MARKER}
    proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env, cwd=ROOT)
    try:
        for _ in range(120):
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited, see {log}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2):
                    break
            except OSError:
                await asyncio.sleep(0.5)
        else:
            raise RuntimeError(f"llama-server not ready, see {log}")
        yield {}
    finally:
        proc.terminate()
        proc.wait()


server = MCPServer(
    "drive-vlm",
    instructions="Ask a fine-tuned 500M vision-language model about one front-camera photo of a driving scene. "
                 "Each result includes test_score and no_image_score for that question type: if test_score is not "
                 "clearly higher than no_image_score, the answer is little better than a guess.",
    lifespan=lifespan,
)


def checked_image(image_path):
    """Only image files under the allowed folders can be read."""
    path = Path(image_path)
    path = (path if path.is_absolute() else ROOT / path).resolve()
    roots = [Path(r).resolve() for r in args.image_root]
    if path.suffix.lower() not in IMAGE_TYPES or not any(path.is_relative_to(r) for r in roots):
        shown = ", ".join(os.path.relpath(r, ROOT) for r in roots)
        raise ToolError(f"image_path must be a .jpg/.png under {shown}")
    if not path.is_file():
        raise ToolError(f"no such image: {image_path}")
    return path


async def ask(kind, image_path, **coords):
    template, score, baseline, metric = QUESTIONS[kind]
    question = template.format(**coords)
    image = base64.b64encode(checked_image(image_path).read_bytes()).decode()
    payload = {"prompt": {"prompt_string": PROMPT.format(question=question), "multimodal_data": [image]},
               "n_predict": 64, "temperature": 0, "cache_prompt": True, "stop": ["<end_of_utterance>"]}
    t0 = time.perf_counter()
    res = await asyncio.to_thread(post, f"http://127.0.0.1:{args.port}/completion", payload)
    return {"question": question, "answer": res["content"].strip(), "seconds": round(time.perf_counter() - t0, 2),
            "photo_cache_reused": res["timings"]["prompt_n"] < 100,
            "test_score": score, "no_image_score": baseline, "metric": metric}


def check_point(x_percent, y_percent):
    if not (0 <= x_percent <= 100 and 0 <= y_percent <= 100):
        raise ToolError("x_percent and y_percent must be between 0 and 100")


@server.tool()
async def traffic_elements(image_path: str) -> dict:
    """Is there any traffic element (light, sign, crosswalk...) in the front view? Yes/no with a short sentence."""
    return await ask("traffic_elements", image_path)


@server.tool()
async def traffic_signal(image_path: str) -> dict:
    """Which traffic signal should the ego vehicle pay attention to (e.g. 'Red light.', 'None.')?"""
    return await ask("traffic_signal", image_path)


@server.tool()
async def objects_in_front(image_path: str) -> dict:
    """Which objects (cars, trucks, pedestrians, ...) are in front of the ego car, with rough counts."""
    return await ask("objects_in_front", image_path)


@server.tool()
async def ego_behavior(image_path: str) -> dict:
    """Predicted direction and speed of the ego vehicle. Speed from one still photo is unreliable."""
    return await ask("ego_behavior", image_path)


@server.tool()
async def safe_actions(image_path: str) -> dict:
    """Actions that are safe for the ego vehicle now. Not better than the most common answer on the test set."""
    return await ask("safe_actions", image_path)


@server.tool()
async def dangerous_actions(image_path: str) -> dict:
    """Actions that would be dangerous for the ego vehicle now."""
    return await ask("dangerous_actions", image_path)


@server.tool()
async def object_status(image_path: str, x_percent: int, y_percent: int) -> dict:
    """Is the object at this point (percent of image width and height from the top-left) moving or stationary?"""
    check_point(x_percent, y_percent)
    return await ask("object_status", image_path, x=x_percent, y=y_percent)


@server.tool()
async def describe_object(image_path: str, x_percent: int, y_percent: int) -> dict:
    """Short description (color and type) of the object at this point (percent of image width and height)."""
    check_point(x_percent, y_percent)
    return await ask("describe_object", image_path, x=x_percent, y=y_percent)


@server.tool()
def example_frames(count: int = 5) -> list[str]:
    """Paths of front-camera test photos, one per scene (scenes never used in training), to try the other tools on."""
    scenes, images = set(), []
    for line in open(ROOT / "data" / "processed" / "test.jsonl"):
        row = json.loads(line)
        if row["scene"] not in scenes:
            scenes.add(row["scene"])
            images.append(row["image"])
        if len(images) >= max(1, min(count, 50)):
            break
    return images


def main():
    global args
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="outputs/gguf/ft-q8_0.gguf")
    ap.add_argument("--mmproj", default="outputs/gguf/mmproj-q8_0.gguf", help="vision file; its size sets the tiles")
    ap.add_argument("--cpu", action="store_true", help="CPU-only llama.cpp build (edge-like) instead of Metal")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--port", type=int, default=8093)
    ap.add_argument("--image-root", action="append", default=None, help="folder photos may be read from (repeatable)")
    args = ap.parse_args()
    args.image_root = args.image_root or [str(ROOT / "data")]
    print(f"drive-vlm MCP server: {args.model} + {args.mmproj} ({'CPU' if args.cpu else 'Metal'})", file=sys.stderr)
    server.run("stdio")


if __name__ == "__main__":
    main()
