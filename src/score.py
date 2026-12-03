"""Score saved answers against the reference answers, per question group, next to a no-image baseline.

Groups (decided by the reference answer):
  yes/no    starts with Yes/No: correct if the first yes/no word of the answer matches
  behavior  "Predict the behavior of the ego vehicle.": direction (1st sentence) and speed (2nd) separately
  short     at most 4 words ("Moving.", "Black SUV."): exact match after normalizing
  long      longer answers ("Keep going at the same speed, ..."): word-overlap F1 from 0 to 1
The no-image baseline gives every question the most common training answer for its template,
so it shows how much can be scored without looking at the photo.

Usage:
    python src/score.py base=results/day3/base.jsonl fine-tuned=results/day3/lora.jsonl
"""
import argparse
import collections
import json
import math
import re
import string

HINT = " Positions are (x, y) in percent of the image width and height."
BEHAVIOR = "Predict the behavior of the ego vehicle."
YES_NO = re.compile(r"\b(yes|no)\b", re.IGNORECASE)
GROUPS = [("yes/no", ["accuracy"]), ("behavior", ["direction", "speed"]), ("short", ["exact"]),
          ("long", ["F1"]), ("all", ["score"])]


def template(question):
    """The question with positions replaced, so every 'object at (x, y)' question shares one template."""
    return re.sub(r"\(\d+, \d+\)", "(X)", question.replace(HINT, ""))


def norm(text):
    """Lowercase, drop punctuation and a/an/the, single spaces."""
    text = "".join(ch for ch in text.lower() if ch not in string.punctuation)
    return " ".join(w for w in text.split() if w not in ("a", "an", "the"))


def first_yes_no(text):
    m = YES_NO.search(text)
    return m.group(1).lower() if m else None


def sentences(text):
    return [norm(s) for s in re.split(r"(?<=\.)\s+", text.strip()) if norm(s)]


def word_f1(pred, ref):
    """Overlap of words: 1 = same words, 0 = none shared."""
    p, r = norm(pred).split(), norm(ref).split()
    same = sum((collections.Counter(p) & collections.Counter(r)).values())
    if not same:
        return 0.0
    precision, recall = same / len(p), same / len(r)
    return 2 * precision * recall / (precision + recall)


def group(row):
    if row["question"] == BEHAVIOR:
        return "behavior"
    if re.match(r"(yes|no)\b", row["answer"], re.IGNORECASE):
        return "yes/no"
    return "short" if len(row["answer"].split()) <= 4 else "long"


def score(row, pred):
    """Metrics for one answer. 'score' is the one number used for per-template and overall means."""
    g = group(row)
    if g == "yes/no":
        s = float(first_yes_no(pred) == first_yes_no(row["answer"]))
        return {"accuracy": s, "score": s}
    if g == "behavior":
        ref, out = sentences(row["answer"]), sentences(pred) + ["", ""]
        direction, speed = float(out[0] == ref[0]), float(out[1] == ref[1])
        return {"direction": direction, "speed": speed, "score": direction * speed}
    if g == "short":
        s = float(norm(pred) == norm(row["answer"]))
        return {"exact": s, "score": s}
    s = word_f1(pred, row["answer"])
    return {"F1": s, "score": s}


def mean_ci(values):
    """Mean and half-width of a 95% interval (normal approximation)."""
    n = len(values)
    m = sum(values) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in values) / max(1, n - 1))
    return m, 1.96 * sd / math.sqrt(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("systems", nargs="+", help="name=predictions.jsonl from predict.py")
    ap.add_argument("--data", default="data/processed/test.jsonl")
    ap.add_argument("--train", default="data/processed/train.jsonl")
    ap.add_argument("--templates", type=int, default=15, help="how many question templates to list")
    ap.add_argument("--json", help="also write the numbers to this file")
    args = ap.parse_args()

    rows = {r["id"]: r for r in map(json.loads, open(args.data))}

    counts = collections.defaultdict(collections.Counter)
    for r in map(json.loads, open(args.train)):
        counts[template(r["question"])][r["answer"]] += 1
    fallback = sum(counts.values(), collections.Counter()).most_common(1)[0][0]

    def prior(question):
        c = counts.get(template(question))
        return c.most_common(1)[0][0] if c else fallback

    preds = {"no-image": {i: prior(r["question"]) for i, r in rows.items()}}
    for spec in args.systems:
        name, path = spec.split("=", 1)
        preds[name] = {p["id"]: p["pred"] for p in map(json.loads, open(path))}
    ids = [i for i in rows if all(i in p for p in preds.values())]
    if len(ids) < len(rows):
        print(f"note: scoring the {len(ids)} of {len(rows)} rows that every system answered\n")
    names = list(preds)
    scores = {name: {i: score(rows[i], preds[name][i]) for i in ids} for name in names}

    result = {name: {} for name in names}
    print("| Group | n | Metric | " + " | ".join(names) + " |")
    print("|---|---|---|" + "---|" * len(names))
    for g, metrics in GROUPS:
        sel = [i for i in ids if g == "all" or group(rows[i]) == g]
        for m in metrics:
            cells = []
            for name in names:
                mu, ci = mean_ci([scores[name][i][m] for i in sel])
                cells.append(f"{mu:.2f} ± {ci:.2f}")
                result[name][f"{g} {m}"] = round(mu, 4)
            print(f"| {g} | {len(sel)} | {m} | " + " | ".join(cells) + " |")

    # Same rows for every system, so compare row by row: the interval of the differences is much tighter.
    print("\nPaired difference in 'score' against the no-image baseline, all rows:")
    for name in names[1:]:
        mu, ci = mean_ci([scores[name][i]["score"] - scores["no-image"][i]["score"] for i in ids])
        print(f"  {name}: {mu:+.3f} ± {ci:.3f}")
        result[name]["all score minus no-image"] = round(mu, 4)

    by_template = collections.defaultdict(list)
    for i in ids:
        by_template[template(rows[i]["question"])].append(i)
    top = sorted(by_template.items(), key=lambda kv: -len(kv[1]))[:args.templates]
    if top:
        print("\n| Question template | Group | n | " + " | ".join(names) + " |")
        print("|---|---|---|" + "---|" * len(names))
    for t, sel in top:
        groups = "/".join(sorted({group(rows[i]) for i in sel}))
        means = [sum(scores[name][i]["score"] for i in sel) / len(sel) for name in names]
        print(f"| {t} | {groups} | {len(sel)} | " + " | ".join(f"{m:.2f}" for m in means) + " |")
        for name, m in zip(names, means):
            result[name][f"template: {t}"] = round(m, 4)

    print("\n± is a 95% interval. 'score' = accuracy, exact match, F1, or behavior direction and speed both right.")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"rows": len(ids), "scores": result}, f, indent=2)


if __name__ == "__main__":
    main()
