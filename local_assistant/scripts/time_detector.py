"""Time ONNX detectors on test photos, and (with --hazards) score them, without the AI.

Uses OnnxDetector, the same OpenCV code the Jetson runs, so the numbers carry over.

    python scripts/time_detector.py                                  # every models/*.onnx, all test sets
    python scripts/time_detector.py models/yolo26s.onnx --sets general_1 --show
    python scripts/time_detector.py models/yoloe-11s-hazards.onnx --hazards

--show      print what each model found in each photo (after the same filter the AI gets)
--hazards   test_sets/detector/hazards: for every HAZARD_WORD, count photos where it is in the
            `objects` column and the model found it (hit), missed it, or found it but it
            isn't there (false alarm). Write the `objects` column before running this.
--split     dev|test: only that half of test_sets/detector/hazards
--combine   also score all the given models together (CombinedDetector, as in the assistant)
"""

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from apa_local.detections import HAZARD_WORDS, CombinedDetector, OnnxDetector, relevant  # noqa: E402
from apa_local.test_sets import set_folder  # noqa: E402

HAZARDS = set_folder("detector/hazards")


def photos(sets: list[str]) -> list[Path]:
    out = []
    for name in sets:
        out += sorted(p for p in set_folder(name).glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="*", help="ONNX files (default: every models/*.onnx)")
    p.add_argument("--sets", nargs="+", default=["dev/general_1", "dev/general_2", "dev/general_3"])
    p.add_argument("--min-confidence", type=float, default=0.25)
    p.add_argument("--show", action="store_true")
    p.add_argument("--hazards", action="store_true")
    p.add_argument("--split", choices=["dev", "test"])
    p.add_argument("--combine", action="store_true")
    a = p.parse_args()

    import cv2

    models = [Path(m) for m in a.models] or sorted((ROOT / "models").glob("*.onnx"))
    sets = ["detector/hazards"] if a.hazards else a.sets
    files = photos(sets)
    if a.split:
        keep = {r["photo_file"] for r in csv.DictReader(open(HAZARDS / "questions.csv"))
                if r.get("split") == a.split}
        files = [f for f in files if f.name in keep]
    if not files:
        sys.exit(f"no photos in {', '.join(sets)} (scripts/get_test_sets.py, or add them)")
    frames = {f: cv2.imread(str(f)) for f in files}

    class _Nothing:
        def detect(self, frame):
            return []

    dets = [(m.name, OnnxDetector(str(m), a.min_confidence)) for m in models]
    if a.combine:
        dets.append(("combined", CombinedDetector(_Nothing(), [d for _, d in dets])))
    for name, det in dets:
        det.detect(next(iter(frames.values())))  # warm-up, not timed
        ms, found = [], {}
        for f, frame in frames.items():
            t = time.perf_counter()
            seen = det.detect(frame)
            ms.append((time.perf_counter() - t) * 1000)
            found[f] = seen
        n = len(det.names) if hasattr(det, "names") else sum(len(e.names) for e in det.extras)
        print(f"{name:28s} {n:3d} classes  median {statistics.median(ms):6.1f} ms  "
              f"(min {min(ms):.1f}, max {max(ms):.1f}) over {len(ms)} photos")
        if a.show:
            for f, seen in found.items():
                kept = relevant(seen)
                print(f"   {f.parent.name}/{f.name}: "
                      + (", ".join(f"{s.label} {s.confidence:.2f}" for s in kept) or "-"))
        if a.hazards:
            score_hazards(found)


def score_hazards(found: dict) -> None:
    rows = {r["photo_file"]: r for r in csv.DictReader(open(HAZARDS / "questions.csv"))}
    tally = {w: [0, 0, 0] for w in HAZARD_WORDS}  # hit, miss, false alarm
    for f, seen in found.items():
        row = rows.get(f.name)
        if row is None:
            continue
        there = {w.strip() for w in (row.get("objects") or "").split(";") if w.strip()}
        got = {s.label for s in relevant(seen)}
        for w in HAZARD_WORDS:
            if w in there and w in got:
                tally[w][0] += 1
            elif w in there:
                tally[w][1] += 1
            elif w in got:
                tally[w][2] += 1
    print("   word       hit  miss  false alarm")
    for w, (hit, miss, fa) in tally.items():
        print(f"   {w:9s} {hit:4d} {miss:5d} {fa:12d}")


if __name__ == "__main__":
    main()
