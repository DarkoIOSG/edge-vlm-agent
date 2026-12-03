"""Render an agent trace (results/day5/*.json) as a GIF: the camera frame on top, the agent's output below.

Lines appear with the recorded tool timings. The agent LLM's recorded total time is split evenly
between planning and writing, because per-turn LLM times are not in the trace.

Usage:
    python scripts/make_demo_gif.py results/day5/<frame>.json --out docs/demo.gif
"""
import argparse
import json
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, PHOTO_H, PANEL_H, PAD, LINE_H, WRAP = 960, 540, 362, 14, 19, 104
COLORS = {"cmd": (150, 150, 150), "tool": (110, 200, 255), "text": (230, 230, 230), "label": (120, 220, 120),
          "warn": (255, 150, 60), "dim": (130, 130, 130), "note": (200, 200, 120)}


def font(size):
    for path in ("/System/Library/Fonts/Menlo.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def events(trace):
    """(seconds after start, color, text) for every line of the replay."""
    name = Path(trace["image"]).name
    t, out = 0.0, [(0.0, "cmd", f"$ python src/agent.py --image .../{name[:40]}... --cpu")]
    half = trace["llm_seconds"] / 2
    t += half
    out.append((t, "dim", f"agent LLM ({trace['setup']['llm']}) picks tools ... {half:.1f} s"))
    for s in trace["steps"]:
        t += s["seconds"]
        out.append((t, "tool", f"-> {s['tool']}()  {s['seconds']:.2f} s: {s.get('answer', s.get('error'))}"))
    t += half
    out.append((t, "dim", f"agent LLM writes the report ... {half:.1f} s"))
    for line in trace["report"].splitlines():
        out.append((t, "label" if not line.startswith("Uncertain") else "note", line))
    for issue in trace["safety_check"] or ["no conflicts found"]:
        out.append((t, "warn" if trace["safety_check"] else "label", f"Safety check: {issue}"))
    out.append((t, "dim", f"[{trace['seconds']:.1f} s total on the CPU: agent LLM {trace['llm_seconds']:.1f} s, "
                          f"VLM tools {trace['vlm_seconds']:.1f} s]"))
    return out


def frame(photo, shown, fonts):
    img = Image.new("RGB", (W, PHOTO_H + PANEL_H), (18, 18, 22))
    img.paste(photo, (0, 0))
    d = ImageDraw.Draw(img)
    d.rectangle([0, PHOTO_H - 24, W, PHOTO_H], fill=(0, 0, 0))
    d.text((PAD, PHOTO_H - 20), "Front camera, nuScenes (CC BY-NC-SA 4.0). Replay of a recorded agent trace, "
                                "real tool timings, M4 Pro CPU, 6 threads.", fill=COLORS["dim"], font=fonts[1])
    y = PHOTO_H + PAD
    for _, color, text in shown:
        for i, part in enumerate(textwrap.wrap(text, WRAP, subsequent_indent="     ") or [""]):
            if y + LINE_H > PHOTO_H + PANEL_H - PAD:
                return img
            d.text((PAD, y), part, fill=COLORS[color], font=fonts[0])
            y += LINE_H
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--out", default="docs/demo.gif")
    ap.add_argument("--hold", type=float, default=6.0, help="seconds to show the final frame")
    args = ap.parse_args()

    trace = json.loads(Path(args.trace).read_text())
    photo = Image.open(trace["image"]).convert("RGB").resize((W, PHOTO_H))
    fonts = (font(14), font(12))
    evs = events(trace)
    times = sorted({t for t, _, _ in evs})
    frames = [frame(photo, [e for e in evs if e[0] <= t], fonts) for t in times]
    durations = [max(60, int((b - a) * 1000)) for a, b in zip(times, times[1:])] + [int(args.hold * 1000)]
    palette = frames[-1].quantize(colors=256, method=Image.Quantize.FASTOCTREE)  # keeps small red lights
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print(f"{args.out}: {len(frames)} frames, {sum(durations) / 1000:.1f} s, {Path(args.out).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
