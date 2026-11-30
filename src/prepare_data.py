"""DriveLM-nuScenes -> front-camera VQA JSONL with a scene-level split.

Usage:
    python src/prepare_data.py --qa data/v1_1_train_nus.json --images data/drivelm_imgs \
        --out data/processed --max-per-frame 4 --seed 0
"""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

CAM_TAG = re.compile(r"<(c\d+),(CAM_[A-Z_]+),([\d.]+),([\d.]+)>")
KEEP_CATEGORIES = ("perception", "planning", "behavior")
# Places the front camera cannot see. Untagged QA still names them in plain words
# ("moving cars to the back right of the ego car"). Plain "turn left" must stay valid.
OFF_VIEW = re.compile(
    r"\b(?:front|back|rear)[\s-]+(?:left|right)\b"
    r"|\b(?:left|right)[\s-]+(?:front|back|rear)\b"
    r"|\b(?:back|rear|left|right)(?:\s+(?:hand\s+)?side)?\s+of\s+the\s+ego\b"
    r"|\bbehind\s+(?:the\s+ego|us|me)\b"
    r"|\b(?:to|in|on|at|from)\s+the\s+(?:back|rear)\b(?!\s+of\s+the\s+(?!ego))",
    re.IGNORECASE,
)


def front_only(text: str) -> bool:
    """True if text has no other-camera tag and names no place outside the front view.

    The wording check is a heuristic: review the printed sample of kept questions.
    """
    tags_ok = all(cam == "CAM_FRONT" for _, cam, _, _ in CAM_TAG.findall(text))
    return tags_ok and not OFF_VIEW.search(text)


def clean(text: str) -> str:
    """<c1,CAM_FRONT,1088.3,497.5> -> 'the object at (1088, 498)'."""
    return CAM_TAG.sub(lambda m: f"the object at ({round(float(m[3]))}, {round(float(m[4]))})", text).strip()


def index_images(root: Path) -> dict:
    return {p.name: p for p in root.rglob("*.jpg")}


def build_rows(qa: dict, images: dict, max_per_frame: int, rng: random.Random):
    rows, missing, dropped = [], 0, 0
    for scene_token, scene in qa.items():
        for frame_token, frame in scene.get("key_frames", {}).items():
            front = frame.get("image_paths", {}).get("CAM_FRONT")
            img = images.get(Path(front).name) if front else None
            if img is None:
                missing += 1
                continue
            cands = []
            for cat in KEEP_CATEGORIES:
                for item in frame.get("QA", {}).get(cat, []):
                    q, a = item.get("Q", ""), item.get("A", "")
                    if not (q and a):
                        continue
                    if front_only(q) and front_only(a):
                        cands.append((cat, clean(q), clean(a)))
                    else:
                        dropped += 1
            rng.shuffle(cands)
            for i, (cat, q, a) in enumerate(cands[:max_per_frame]):
                rows.append({"id": f"{frame_token}_{i}", "scene": scene_token, "image": str(img),
                             "category": cat, "question": q, "answer": a})
    return rows, missing, dropped


def split_by_scene(rows, rng, val=0.1, test=0.1):
    scenes = sorted({r["scene"] for r in rows})
    rng.shuffle(scenes)
    n_val, n_test = int(len(scenes) * val), int(len(scenes) * test)
    test_s, val_s = set(scenes[:n_test]), set(scenes[n_test:n_test + n_val])
    out = {"train": [], "val": [], "test": []}
    for r in rows:
        out["test" if r["scene"] in test_s else "val" if r["scene"] in val_s else "train"].append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--max-per-frame", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    qa = json.loads(Path(args.qa).read_text())
    images = index_images(Path(args.images))
    rows, missing, dropped = build_rows(qa, images, args.max_per_frame, rng)
    splits = split_by_scene(rows, rng)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        with open(out / f"{name}.jsonl", "w") as f:
            for r in part:
                f.write(json.dumps(r) + "\n")

    print(f"images indexed: {len(images)} | frames w/o front image: {missing} | QA dropped (not front view): {dropped}")
    print("most common kept questions (check that a front image can answer them):")
    for q, n in Counter(r["question"] for r in rows).most_common(15):
        print(f"  {n:5d}  {q}")
    for name, part in splits.items():
        cats = Counter(r["category"] for r in part)
        print(f"{name:5s} rows={len(part):6d} scenes={len({r['scene'] for r in part}):4d} {dict(cats)}")
    leak = {r["scene"] for r in splits["train"]} & {r["scene"] for r in splits["test"]}
    assert not leak, "scene leakage between train and test"


if __name__ == "__main__":
    main()
