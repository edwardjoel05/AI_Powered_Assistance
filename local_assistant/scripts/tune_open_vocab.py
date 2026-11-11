"""Tune an open-vocabulary detector's words, per-word cut-offs and input size on the DEV half
of test_sets/detector/hazards (RESULTS section 23). Never looks at the test half.

    python scripts/tune_open_vocab.py yoloe      # YOLOE-11s
    python scripts/tune_open_vocab.py world      # YOLO-World v2 s

Writes vocab/<name>-tuned.names.txt (tracked in git; one class per line: `label[=hazard word]
[cut-off]`) and data/tune_<name>.json (every vocabulary tried and its dev score). Then export
the model with it: python scripts/export_detector.py --yoloe --vocab vocab/yoloe-11s-tuned.names.txt

Why whole vocabularies: these models give each box only its best-scoring label, so the words
compete. "railing" alone found 11/81 railings; with "handrail" in the list ~50 (section 22).

Search (greedy, fixed before running):
1. Background words: none / SMALL / LARGE block (labels the assistant ignores, but which stop
   unrelated things from being called a hazard). Keep the block with the best total.
2. For each hazard word, try each synonym; keep it if the total dev score rises by > 0.005.
3. Per-word cut-off: best F1 with false alarms on at most 10% of dev photos without the word.
4. Input size 640 vs 960 with the final words.
Score per word = that F1 (photo level: is there a box with the word anywhere). Total = sum
over stairs, door, railing, pole. Curbs are left out (no detector found them, section 22).
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import cv2

LA = Path(__file__).resolve().parents[1]
WORDS = ["stairs", "door", "railing", "pole"]
SYNONYMS = {
    "stairs": ["staircase", "steps", "stairway", "flight of stairs", "stair"],
    "door": ["glass door", "doorway", "entrance door", "front door", "double door"],
    "railing": ["handrail", "fence", "guardrail", "banister", "balustrade"],
    "pole": ["post", "bollard", "lamp post", "sign post", "street light", "utility pole"],
}
SMALL = ["person", "car", "tree", "wall", "window", "building"]
LARGE = SMALL + ["bench", "chair", "table", "bicycle", "bus", "truck", "sign", "plant",
                 "sidewalk", "road", "grass", "floor", "ceiling", "column", "pillar", "elevator",
                 "escalator", "ramp", "trash can", "traffic light", "bag", "dog"]
CUTOFFS = [round(0.02 * i, 2) for i in range(1, 26)]  # 0.02 .. 0.50
MAX_FALSE_ALARM = 0.10
MODELS = {"yoloe": "yoloe-11s-seg.pt", "world": "yolov8s-worldv2.pt"}


def word_of(label: str) -> str | None:
    if label in WORDS:
        return label
    for w, syns in SYNONYMS.items():
        if label in syns:
            return w
    return None


class Tuner:
    def __init__(self, kind: str, photos: list[Path], truth: dict[str, set[str]]) -> None:
        os.chdir(LA / "models")
        if kind == "yoloe":
            from ultralytics import YOLOE
            self.model = YOLOE(MODELS[kind])
        else:
            from ultralytics import YOLOWorld
            self.model = YOLOWorld(MODELS[kind])
        self.kind = kind
        self.frames = {p.name: cv2.imread(str(p)) for p in photos}
        self.truth = truth
        self.cache: dict[tuple, dict] = {}

    def best_scores(self, vocab: list[str], imgsz: int = 640) -> dict[str, dict[str, float]]:
        """Per photo, the best score each hazard word got with this vocabulary."""
        key = (tuple(vocab), imgsz)
        if key not in self.cache:
            if self.kind == "yoloe":
                self.model.set_classes(vocab, self.model.get_text_pe(vocab))
            else:
                self.model.set_classes(vocab)
            out = {}
            for name, frame in self.frames.items():
                r = self.model.predict(frame, conf=0.01, imgsz=imgsz, verbose=False)[0]
                best: dict[str, float] = {}
                for b in r.boxes:
                    w = word_of(r.names[int(b.cls)])
                    if w:
                        best[w] = max(best.get(w, 0.0), float(b.conf))
                out[name] = best
            self.cache[key] = out
        return self.cache[key]

    def score(self, vocab: list[str], imgsz: int = 640) -> tuple[float, dict]:
        best = self.best_scores(vocab, imgsz)
        total, per = 0.0, {}
        for w in WORDS:
            pos = [p for p, t in self.truth.items() if w in t]
            neg = [p for p, t in self.truth.items() if w not in t]
            choice = (0.0, None, 0, 0)
            for c in CUTOFFS:
                hit = sum(best[p].get(w, 0) >= c for p in pos)
                fa = sum(best[p].get(w, 0) >= c for p in neg)
                if fa > MAX_FALSE_ALARM * len(neg):
                    continue
                f1 = 2 * hit / (2 * hit + (len(pos) - hit) + fa) if hit else 0.0
                if f1 > choice[0]:
                    choice = (f1, c, hit, fa)
            per[w] = {"f1": round(choice[0], 3), "cutoff": choice[1], "found": choice[2],
                      "of": len(pos), "false_alarms": choice[3], "without": len(neg)}
            total += choice[0]
        return round(total, 3), per


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=list(MODELS))
    a = ap.parse_args()
    folder = LA / "test_sets" / "detector" / "hazards"
    rows = [r for r in csv.DictReader(open(folder / "questions.csv")) if r["split"] == "dev"]
    truth = {r["photo_file"]: {w for w in r["objects"].split(";") if w} for r in rows}
    t = Tuner(a.kind, [folder / p for p in truth], truth)
    log = []

    def trial(vocab, imgsz=640, note=""):
        total, per = t.score(vocab, imgsz)
        log.append({"vocab": vocab, "imgsz": imgsz, "total": total, "per_word": per, "note": note})
        print(f"{total:5.3f}  {note:28s} " + "  ".join(f"{w} {per[w]['found']}/{per[w]['of']} fa{per[w]['false_alarms']}"
                                                  for w in WORDS), flush=True)
        return total

    base = list(WORDS)
    best_total = trial(base, note="4 words")
    context = []
    for name, block in (("small background", SMALL), ("large background", LARGE)):
        s = trial(base + block, note=name)
        if s > best_total + 0.005:
            best_total, context = s, block
    words = list(base)
    for w in WORDS:
        for syn in SYNONYMS[w]:
            s = trial(words + [syn] + context, note=f"+ {syn}")
            if s > best_total + 0.005:
                best_total = s
                words.append(syn)
    vocab = words + context
    final640 = trial(vocab, note="final 640")
    final960 = trial(vocab, 960, note="final 960")
    imgsz = 960 if final960 > final640 + 0.05 else 640  # 960 costs ~2x time: needs a clear gain
    _, per = t.score(vocab, imgsz)

    stem = MODELS[a.kind].removesuffix(".pt").removesuffix("-seg")
    lines = [f"# tuned on test_sets/detector/hazards dev split; input size {imgsz}"]
    for label in vocab:
        w = word_of(label)
        cut = per[w]["cutoff"] if w and per[w]["cutoff"] is not None else None
        if w and cut is None:
            continue  # never useful within the false-alarm cap: leave it out
        lines.append(label if not w else (f"{label} {cut}" if label == w else f"{label}={w} {cut}"))
    (LA / "vocab").mkdir(exist_ok=True)
    (LA / "vocab" / f"{stem}-tuned.names.txt").write_text("\n".join(lines) + "\n")
    (LA / "data").mkdir(exist_ok=True)
    (LA / "data" / f"tune_{stem}.json").write_text(json.dumps(log, indent=1))
    print(f"\nchose {imgsz} px: " + json.dumps(per))
    print(f"wrote vocab/{stem}-tuned.names.txt")


if __name__ == "__main__":
    main()
