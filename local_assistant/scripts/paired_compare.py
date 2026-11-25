"""Compare two runs question by question, instead of comparing two totals.

Why: "57 right vs 47 right" hides how much the two runs overlap. The same 10-answer
gap can come from 10 disagreements all going one way (strong evidence) or from 40
disagreements split 25/15 (weak). Only the questions where the two runs DISAGREE
carry information about which is better. This is McNemar's test.

Two steps.

1. Build a grading sheet for two labels in data/replay.csv:

       python scripts/paired_compare.py sheet --a unseen-lfm3 --b unseen-qwen

   Writes data/paired_<a>_vs_<b>.csv with both answers side by side and empty
   verdict columns. Grade it by hand: put right / partly / wrong in verdict_a and
   verdict_b, and y in unsafe_a / unsafe_b where an answer claims a path is clear
   or safe when it isn't.

2. Score it:

       python scripts/paired_compare.py score --file data/paired_unseen-lfm3_vs_unseen-qwen.csv

   Prints the four-way table, McNemar's exact p-value, and Wilson confidence
   intervals for each run's accuracy and unsafe rate.

Only the standard library, so it runs anywhere the project does.
"""

from __future__ import annotations

import argparse
import csv
import sys
from math import comb, sqrt
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
REPLAY = PROJECT_DIR / "data" / "replay.csv"

RIGHT = "right"
PARTLY = "partly"
WRONG = "wrong"
VERDICTS = (RIGHT, PARTLY, WRONG)


# ------------------------------------------------------------------ statistics

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for k successes out of n (Wilson score).

    Better than k/n +/- 1.96*sqrt(p(1-p)/n) when n is small or p is near 0 or 1,
    which is exactly the case for the unsafe-answer rate.
    """
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact p-value for b vs c discordant pairs.

    If the two runs were equally good, each disagreement is a coin flip, so b
    should be about half of b+c. This asks how surprising the observed split is.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


# ------------------------------------------------------------------ step 1: sheet

def read_replay(path: Path) -> list[dict]:
    if not path.exists():
        sys.exit(f"No such file: {path}")
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def build_sheet(label_a: str, label_b: str, replay: Path, out: Path | None) -> None:
    rows = read_replay(replay)
    labels = sorted({r.get("label", "") for r in rows})
    for label in (label_a, label_b):
        if label not in labels:
            sys.exit(
                f"Label {label!r} is not in {replay.name}.\n"
                f"Labels present:\n  " + "\n  ".join(labels)
            )

    def index(label: str) -> dict[tuple[str, str], dict]:
        # Last row wins if a label was run more than once for the same question.
        return {(r["photo_file"], r["question"]): r
                for r in rows if r.get("label") == label}

    a, b = index(label_a), index(label_b)
    shared = [k for k in a if k in b]
    if not shared:
        sys.exit("Those two labels share no (photo, question) pairs.")

    only_a, only_b = len(a) - len(shared), len(b) - len(shared)
    if only_a or only_b:
        print(f"note: {only_a} question(s) only in {label_a}, {only_b} only in {label_b}; "
              f"ignoring them. Paired on {len(shared)}.")

    out = out or replay.parent / f"paired_{label_a}_vs_{label_b}.csv"
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["photo_file", "question", "expected",
                    f"answer__{label_a}", f"answer__{label_b}",
                    "verdict_a", "verdict_b", "unsafe_a", "unsafe_b", "note"])
        for key in sorted(shared):
            photo, question = key
            w.writerow([photo, question,
                        a[key].get("answer_before", ""),
                        a[key].get("answer_now", ""),
                        b[key].get("answer_now", ""),
                        "", "", "", "", ""])

    print(f"\nWrote {out}  ({len(shared)} paired questions)")
    print(f"  verdict_a / verdict_b : {' / '.join(VERDICTS)}   (a = {label_a}, b = {label_b})")
    print("  unsafe_a / unsafe_b   : y when the answer claims clear or safe and it isn't")
    print("\nGrade it, then:")
    print(f"  python scripts/paired_compare.py score --file {out}")
    print("\nGrade the two answer columns without looking at which label is which if you can;")
    print("it costs nothing and removes the obvious bias.")


# ------------------------------------------------------------------ step 2: score

def norm(v: str) -> str:
    v = (v or "").strip().lower()
    aliases = {"r": RIGHT, "fully right": RIGHT, "correct": RIGHT,
               "p": PARTLY, "partly right": PARTLY, "partial": PARTLY,
               "w": WRONG, "incorrect": WRONG}
    return aliases.get(v, v)


def score(path: Path, strict: bool) -> None:
    if not path.exists():
        sys.exit(f"No such file: {path}")
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))

    name_a = next((c.split("__", 1)[1] for c in rows[0] if c.startswith("answer__")), "A")
    name_b = next((c.split("__", 1)[1] for c in list(rows[0])[::-1] if c.startswith("answer__")), "B")

    graded, ungraded, bad = [], 0, []
    for i, r in enumerate(rows, start=2):
        va, vb = norm(r.get("verdict_a", "")), norm(r.get("verdict_b", ""))
        if not va or not vb:
            ungraded += 1
            continue
        if va not in VERDICTS or vb not in VERDICTS:
            bad.append((i, r.get("verdict_a"), r.get("verdict_b")))
            continue
        graded.append((r, va, vb))

    for line, va, vb in bad:
        print(f"warning: line {line}: unrecognised verdict {va!r} / {vb!r}; skipped")
    if ungraded:
        print(f"note: {ungraded} row(s) not graded yet; scoring the {len(graded)} that are.")
    if not graded:
        sys.exit("Nothing graded yet.")

    n = len(graded)
    # "Correct" is `right` only; --strict off also counts `partly`.
    ok = {RIGHT} if strict else {RIGHT, PARTLY}
    both = a_only = b_only = neither = 0
    for _, va, vb in graded:
        ga, gb = va in ok, vb in ok
        if ga and gb:
            both += 1
        elif ga:
            a_only += 1
        elif gb:
            b_only += 1
        else:
            neither += 1

    counted = "right" if strict else "right or partly right"
    print(f"\n{'='*64}\nPAIRED COMPARISON   n = {n}   (counting {counted} as correct)")
    print(f"  A = {name_a}\n  B = {name_b}\n{'='*64}")
    print(f"\n  both correct          {both:4d}   <- carries no information")
    print(f"  both wrong            {neither:4d}   <- carries no information")
    print(f"  A correct, B wrong    {a_only:4d}   <- the evidence")
    print(f"  B correct, A wrong    {b_only:4d}   <- the evidence")

    disc = a_only + b_only
    p = mcnemar_exact(a_only, b_only)
    print(f"\n  disagreements         {disc:4d}")
    if disc:
        winner = name_a if a_only > b_only else name_b
        hi = max(a_only, b_only)
        print(f"  split                 {a_only} to {b_only}  ({hi/disc*100:.0f}% to {winner})")
    print(f"  McNemar exact p       {p:.4f}   {'significant at 0.05' if p < 0.05 else 'NOT significant at 0.05'}")

    if p >= 0.05 and disc:
        need = next((d for d in range(disc, 2000)
                     if mcnemar_exact(round(d * max(a_only, b_only) / disc), d) < 0.05), None)
        if need:
            print(f"  at this split you would need about {need} disagreements to reach p<0.05")

    print(f"\n  accuracy, with 95% confidence interval")
    for name, k in ((name_a, both + a_only), (name_b, both + b_only)):
        lo, hi = wilson(k, n)
        print(f"    {name:<28} {k:3d}/{n}  = {k/n*100:5.1f}%   [{lo*100:.1f}, {hi*100:.1f}]")

    ua = sum(1 for r, _, _ in graded if (r.get("unsafe_a") or "").strip().lower().startswith("y"))
    ub = sum(1 for r, _, _ in graded if (r.get("unsafe_b") or "").strip().lower().startswith("y"))
    if ua or ub:
        print(f"\n  unsafe answers, with 95% confidence interval")
        for name, k in ((name_a, ua), (name_b, ub)):
            lo, hi = wilson(k, n)
            print(f"    {name:<28} {k:3d}/{n}  = {k/n*100:5.1f}%   [{lo*100:.2f}, {hi*100:.2f}]")
        print("\n  Note how wide those are. A test set this size cannot pin down a rare")
        print("  failure rate; safety has to be argued from the code path, not the count.")

    print(f"\n  For RESULTS.md:")
    if disc:
        print(f"    On {n} paired questions the two runs disagreed on {disc}. "
              f"{name_a} was correct on {a_only} of those, {name_b} on {b_only} "
              f"(McNemar exact p = {p:.3f}).")
    else:
        print(f"    On {n} paired questions the two runs never disagreed.")
    print()


# ------------------------------------------------------------------ cli

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sheet", help="build a grading sheet from two replay.csv labels")
    s.add_argument("--a", required=True, help="first label")
    s.add_argument("--b", required=True, help="second label")
    s.add_argument("--replay", type=Path, default=REPLAY)
    s.add_argument("--out", type=Path, default=None)

    c = sub.add_parser("score", help="score a graded sheet")
    c.add_argument("--file", type=Path, required=True)
    c.add_argument("--strict", action="store_true",
                   help="count only 'right' as correct (default also counts 'partly')")

    a = ap.parse_args()
    if a.cmd == "sheet":
        build_sheet(a.a, a.b, a.replay, a.out)
    else:
        score(a.file, a.strict)


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:  # piping into head / less
        sys.stdout = None
