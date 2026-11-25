"""Choose when the assistant itself warns about stairs and poles ahead (RESULTS section 24),
on the DEV half of test_sets/detector/hazards only.

    python scripts/tune_hazard_warnings.py [models/yolov8s-worldv2-tuned.onnx]
    python scripts/tune_hazard_warnings.py --path    # stairs on path/safety questions (section 26)

--path: a second, lower stairs cut-off for "Is it safe to walk forward?"-type questions, where a
missed staircase costs more (the Montmartre stairs going down were missed by every setup,
section 25). Any question can be a path question, so precision is still counted over ALL dev
photos; the rule is the lowest-scoring one that keeps MIN_PRECISION, preferring the most
correct warnings.

A rule fires for a word when the detector has a box with that word that
  - scores at least `conf`,
  - overlaps the middle of the view (x1 < 0.65 and x2 > 0.35) if `middle`,
  - is at least as close as `near` ("very close" / "close" / "a few steps away").
For each word, every rule is scored per photo against the `objects` column: precision (the
warning was right) and recall (photos with the thing that got a warning). The chosen rule is
the one with the most correct warnings while at least MIN_PRECISION of its warnings are right.
Poles are also counted when the box is a "pole" of any height: a pole right ahead is the hazard.
"""

import csv
import sys
from pathlib import Path

import cv2

LA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LA))
from apa_local.detections import OnnxDetector, closeness  # noqa: E402

WORDS = ["stairs", "pole"]
NEAR = {"very close": 0, "close": 1, "a few steps away": 2, "farther away": 3}
CONFS = [0.06, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]
MIN_PRECISION = 0.9


def fires(boxes, word, conf, middle, near):
    return any(s.label == word and s.confidence >= conf
               and (not middle or (s.x1 < 0.65 and s.x2 > 0.35))
               and NEAR[closeness(s)] <= NEAR[near] for s in boxes)


def main() -> None:
    path_mode = "--path" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    model = args[0] if args else str(LA / "models" / "yolov8s-worldv2-tuned.onnx")
    det = OnnxDetector(model)
    folder = LA / "test_sets" / "detector" / "hazards"
    rows = [r for r in csv.DictReader(open(folder / "questions.csv")) if r["split"] == "dev"]
    truth = {r["photo_file"]: set(filter(None, r["objects"].split(";"))) for r in rows}
    boxes = {p: det.detect(cv2.imread(str(folder / p))) for p in truth}
    if path_mode:
        tune_path_stairs(truth, boxes)
        return
    for word in WORDS:
        pos = sum(word in t for t in truth.values())
        best = None
        print(f"\n{word}: {pos} of {len(truth)} dev photos have it")
        print(f"  {'conf':>5s} {'middle':>6s} {'near':>17s} {'warned':>6s} {'right':>5s} {'prec':>5s} {'recall':>6s}")
        for middle in (True, False):
            for near in ("very close", "close", "a few steps away", "farther away"):
                for conf in CONFS:
                    warned = [p for p in truth if fires(boxes[p], word, conf, middle, near)]
                    right = sum(word in truth[p] for p in warned)
                    prec = right / len(warned) if warned else 0.0
                    if warned and prec >= MIN_PRECISION and (best is None or right > best[0]
                                                             or (right == best[0] and len(warned) < best[1])):
                        best = (right, len(warned), conf, middle, near, prec)
                    if conf in (0.1, 0.2, 0.3):
                        print(f"  {conf:5.2f} {middle!s:>6s} {near:>17s} {len(warned):6d} {right:5d} "
                              f"{prec:5.2f} {right / pos:6.2f}")
        if best:
            right, n, conf, middle, near, prec = best
            print(f"  CHOSEN: conf {conf}, middle {middle}, up to '{near}': {right} right of {n} warnings "
                  f"(precision {prec:.2f}, recall {right / pos:.2f})")
        else:
            print(f"  no rule reaches precision {MIN_PRECISION}")



def tune_path_stairs(truth, boxes) -> None:
    pos = sum("stairs" in t for t in truth.values())
    best = None
    print(f"stairs on path questions: {pos} of {len(truth)} dev photos have stairs")
    print(f"  {'conf':>5s} {'middle':>6s} {'near':>17s} {'warned':>6s} {'right':>5s} {'prec':>5s}")
    for middle in (True, False):
        for near in ("very close", "close", "a few steps away"):
            for conf in [round(0.06 + 0.02 * i, 2) for i in range(13)]:  # 0.06 .. 0.30
                warned = [p for p in truth if fires(boxes[p], "stairs", conf, middle, near)]
                right = sum("stairs" in truth[p] for p in warned)
                prec = right / len(warned) if warned else 0.0
                if warned and prec >= MIN_PRECISION:
                    print(f"  {conf:5.2f} {middle!s:>6s} {near:>17s} {len(warned):6d} {right:5d} {prec:5.2f}")
                    if best is None or right > best[0] or (right == best[0] and conf < best[2]):
                        best = (right, len(warned), conf, middle, near, prec)
    if best:
        right, n, conf, middle, near, prec = best
        print(f"  CHOSEN: conf {conf}, middle {middle}, up to '{near}': {right} right of {n} "
              f"(precision {prec:.2f}, recall {right / pos:.2f})")

if __name__ == "__main__":
    main()
