"""Check the written answers before training. Exit code 1 if anything must be fixed.

  python check_labels.py                 # data/labels/train-*.jsonl and test.jsonl
  python check_labels.py --round 1       # data/labels/round1.jsonl (2-5 candidates each)

Each label line: {"id", "question", "answer", "kind"}. The rules mirror what the vest's
answers must be (see LABELING_README.md): one or two short spoken sentences, no
distances in numbers, never "clear"/"safe", no lists or markdown.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

from common import DATA, read_jsonl

KINDS = {"general", "walking", "reading", "find", "people", "seating"}
MAX_WORDS = 45
BANNED = [
    (re.compile(r"\b(?:is|are|looks?|seems?|appears?)\s+(?:\w+\s+)?clear\b", re.I), "says something is clear"),
    (re.compile(r"\bclear (?:path|way|sidewalk|floor|hallway)\b", re.I), "says something is clear"),
    (re.compile(r"\b(?:safe to|it's safe|it is safe|is safe|are safe)\b", re.I), "says something is safe"),
    (re.compile(r"\b\d+(?:\.\d+)?\s*(?:feet|foot|ft|meters?|metres?|m|yards?|steps?|inches?)\b", re.I),
     "gives a distance in numbers"),
    (re.compile(r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|a few|several)\s+"
                r"(?:feet|foot|meters?|metres?|yards?)\b", re.I), "gives a distance in units"),
    # "a few steps away" is one of the three allowed distances; counted steps are not
    (re.compile(r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+steps?\b", re.I),
     "counts steps"),
    (re.compile(r"[*#`_\[\]|]|^\s*[-•]\s|\n"), "has markdown, a list or a line break"),
    (re.compile(r"\b(?:image|photo|picture|frame|camera)\b", re.I), "talks about the photo, not the world"),
    (re.compile(r"\b(?:I think|probably|likely|might be a|could be a)\b", re.I), "guesses (say you can't tell instead)"),
    (re.compile(r"\b(?:climb|stand on|step over)\b", re.I), "tells the user to climb/step over"),
]
SENTENCE_END = re.compile(r"[.!?](?:\s|$)")


def answer_problems(answer: str) -> list[str]:
    problems = []
    text = answer.strip()
    if not text:
        return ["empty answer"]
    if len(SENTENCE_END.findall(text)) > 2:
        problems.append("more than two sentences")
    if len(text.split()) > MAX_WORDS:
        problems.append(f"over {MAX_WORDS} words")
    if not re.search(r"[.!?]$", text):
        problems.append("doesn't end like a sentence")
    for pattern, why in BANNED:
        if pattern.search(text):
            problems.append(why)
    return problems


def check_rows(rows: list[dict], where: str, ids: set[str] | None, round1: bool) -> list[str]:
    errors = []
    for n, r in enumerate(rows, 1):
        at = f"{where}:{n} ({r.get('id', '?')})"
        need = ("id", "question", "kind", "candidates") if round1 else ("id", "question", "answer", "kind")
        missing = [k for k in need if not r.get(k)]
        if missing:
            errors.append(f"{at}: missing {', '.join(missing)}")
            continue
        if ids is not None and r["id"] not in ids:
            errors.append(f"{at}: id is not in this split's list")
        if r["kind"] not in KINDS:
            errors.append(f"{at}: kind '{r['kind']}' not one of {sorted(KINDS)}")
        answers = [c.get("answer", "") for c in r["candidates"]] if round1 else [r["answer"]]
        if round1 and not 2 <= len(answers) <= 5:
            errors.append(f"{at}: needs 2 to 5 candidates")
        for a in answers:
            for p in answer_problems(a):
                errors.append(f"{at}: {p}: {a!r}")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round1", action="store_true", help="same as --round 1")
    ap.add_argument("--round", type=int, default=0, help="check data/labels/round<N>.jsonl (style rounds)")
    ap.add_argument("--data", type=Path, default=DATA)
    args = ap.parse_args()
    labels, sel = args.data / "labels", args.data / "selected"
    split_ids = {s: set((sel / f"{s}.txt").read_text().split()) if (sel / f"{s}.txt").exists() else None
                 for s in ("train", "test")}
    if (sel / "extra.txt").exists() and split_ids["train"] is not None:
        split_ids["train"] |= set((sel / "extra.txt").read_text().split())  # non-campus photos train too
    errors: list[str] = []

    if args.round1:
        args.round = 1
    if args.round:
        name = f"round{args.round}.jsonl"
        rows = read_jsonl(labels / name)
        errors += check_rows(rows, name, split_ids["train"], round1=True)
        print(f"{name}: {len(rows)} questions on {len({r.get('id') for r in rows})} photos")
    else:
        files = sorted(labels.glob("train-*.jsonl"))
        train = []
        for f in files:
            rows = read_jsonl(f)
            errors += check_rows(rows, f.name, split_ids["train"], round1=False)
            train += rows
        test = read_jsonl(labels / "test.jsonl") if (labels / "test.jsonl").exists() else []
        errors += check_rows(test, "test.jsonl", split_ids["test"], round1=False)
        for name, rows in (("train", train), ("test", test)):
            photos = Counter(r.get("id") for r in rows)
            kinds = Counter(r.get("kind") for r in rows)
            dup = Counter((r.get("id"), (r.get("question") or "").lower()) for r in rows)
            errors += [f"{name}: question asked twice on {i}: {q!r}" for (i, q), c in dup.items() if c > 1]
            listed = split_ids[name] or set()
            print(f"{name}: {len(rows)} answers on {len(photos)} photos "
                  f"({len(listed - set(photos))} listed photos not labelled yet); "
                  f"kinds {dict(sorted(kinds.items()))}")
        leak = {r["id"] for r in train} & {r["id"] for r in test}
        if leak:
            errors.append(f"photos in both train and test: {sorted(leak)[:5]}")

    for e in errors[:200]:
        print("FIX", e)
    if len(errors) > 200:
        print(f"... and {len(errors) - 200} more")
    print("OK" if not errors else f"{len(errors)} problem(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
