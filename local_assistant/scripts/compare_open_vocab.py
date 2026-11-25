"""Compare open-vocabulary detectors on test_sets/detector/hazards (RESULTS section 22).

    python scripts/compare_open_vocab.py          # runs all variants (~2 min on a Mac), prints the table

Each variant runs once at a very low cut-off, so any cut-off can be scored afterwards. Scoring
is per photo: a word counts as found if the model put at least one box with that label at or
above the cut-off anywhere in the photo (box positions are not checked), compared with the
`objects` column of questions.csv.

Variants and word mappings were fixed before the first run (Nov 1 2026):
  yoloe11s-5     YOLOE-11s, the 5 hazard words
  yoloe11l-5     YOLOE-11l, the 5 hazard words
  world-5        YOLO-World v2 s, the 5 hazard words
  world-v02      YOLO-World v2 s with V0.2's own vocabulary (V0.2/config.yaml, read only)
  yoloe11s-syn   YOLOE-11s, the 5 words plus common synonyms
Synonyms and V0.2's labels are mapped back to the 5 words with MAP.
"""

import csv
import json
import os
import sys
from pathlib import Path

import cv2
import yaml

LA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LA))
from apa_local.detections import HAZARD_WORDS  # noqa: E402

MAP = {"stairs": "stairs", "staircase": "stairs", "step": "stairs", "steps": "stairs",
       "door": "door", "open door": "door", "closed door": "door", "glass door": "door", "doorway": "door",
       "railing": "railing", "handrail": "railing", "fence": "railing",
       "curb": "curb", "kerb": "curb",
       "pole": "pole", "post": "pole", "bollard": "pole"}
SYNONYMS = ["stairs", "staircase", "steps", "door", "glass door", "doorway", "railing", "handrail",
            "fence", "curb", "kerb", "pole", "post", "bollard"]
VARIANTS = ["yoloe11s-5", "yoloe11l-5", "world-5", "world-v02", "yoloe11s-syn"]
CUTOFFS = (0.05, 0.1, 0.15, 0.25)


def build(name: str):
    from ultralytics import YOLOE, YOLOWorld
    if name.startswith("yoloe"):
        m = YOLOE("yoloe-11l-seg.pt" if "11l" in name else "yoloe-11s-seg.pt")
        words = SYNONYMS if name.endswith("syn") else HAZARD_WORDS
        m.set_classes(words, m.get_text_pe(words))
    else:
        m = YOLOWorld("yolov8s-worldv2.pt")
        if name.endswith("v02"):
            m.set_classes(yaml.safe_load(open(LA.parent / "V0.2/config.yaml"))["model"]["classes"])
        else:
            m.set_classes(HAZARD_WORDS)
    return m


def run(photos: list[Path]) -> dict:
    cwd = os.getcwd()
    os.chdir(LA / "models")  # weights and text encoders download / are found here
    try:
        out = {}
        for name in VARIANTS:
            m = build(name)
            out[name] = {}
            for p in photos:
                r = m.predict(cv2.imread(str(p)), conf=0.01, verbose=False)[0]
                out[name][p.name] = [[MAP[r.names[int(b.cls)]], float(b.conf)] for b in r.boxes
                                     if r.names[int(b.cls)] in MAP]
            print(f"ran {name}", flush=True)
        return out
    finally:
        os.chdir(cwd)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], help="only that half of the set")
    split = ap.parse_args().split
    folder = LA / "test_sets" / "detector" / "hazards"
    truth = {r["photo_file"]: {w for w in r["objects"].split(";") if w}
             for r in csv.DictReader(open(folder / "questions.csv"))
             if not split or r.get("split") == split}
    raw = run([folder / f for f in sorted(truth)])
    (LA / "data").mkdir(exist_ok=True)
    (LA / "data" / "open_vocab_hits.json").write_text(json.dumps(raw))
    print("found = photos where it's present and found / photos with it; FA = false alarms / photos without it")
    for t in CUTOFFS:
        print(f"\n--- cut-off {t}")
        print(f"{'variant':13s}" + "".join(f"{w:>16s}" for w in HAZARD_WORDS))
        for v in VARIANTS:
            cells = []
            for w in HAZARD_WORDS:
                hit = n = fa = neg = 0
                for photo, there in truth.items():
                    got = any(lab == w and c >= t for lab, c in raw[v][photo])
                    if w in there:
                        n += 1
                        hit += got
                    else:
                        neg += 1
                        fa += got
                cells.append(f"{hit}/{n} FA{fa}/{neg}")
            print(f"{v:13s}" + "".join(f"{c:>16s}" for c in cells))


if __name__ == "__main__":
    main()
