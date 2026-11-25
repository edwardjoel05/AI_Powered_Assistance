"""Add non-campus photos (one of the project's test sets) as extra training photos.

  python add_extra_photos.py ../../local_assistant/test_sets/dev/general_3 --tag g3

Training only on campus walks can make the model worse at everything else (homes, shops,
streets, reading receipts). Mixing in ~15% other photos keeps those skills. The photos
are shrunk to the vest's 640 px width without the vest crop, since they come from other
cameras.

Writes views/x<tag>_<name>.jpg, data/selected/extra.txt, manifest rows (split "extra",
blocks of 8 photos so validation gets some too) and data/labels/extra_<tag>_notes.jsonl:
each photo's existing question and reference answer from the test set, for the
labeller to use as a fact check. Labels go in data/labels/train-extra-<tag>.jsonl.

A set used here stops being a fair check of the trained model: compare on the other
sets (dev/general_1, dev/general_2, and test/heldout_nov9 once).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from common import DATA, VEST_JPEG_QUALITY, VEST_WIDTH, read_jsonl

BLOCK = 8


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("set_dir", type=Path, help="a test set folder with questions.csv and the photos")
    ap.add_argument("--tag", required=True, help="short name used in the photo ids, e.g. g3")
    ap.add_argument("--data", type=Path, default=DATA)
    args = ap.parse_args()

    from PIL import Image

    photos = sorted(args.set_dir.glob("*.jpg"))
    if not photos:
        raise SystemExit(f"no photos in {args.set_dir} (download them with scripts/get_test_sets.py)")
    views, sel, labels = args.data / "views", args.data / "selected", args.data / "labels"
    for d in (views, sel, labels):
        d.mkdir(parents=True, exist_ok=True)

    rows = []
    for n, p in enumerate(photos):
        pid = f"x{args.tag}_{p.stem}"
        with Image.open(p) as im:
            im = im.convert("RGB")
            w, h = im.size
            im.resize((VEST_WIDTH, max(1, round(h * VEST_WIDTH / w)))).save(views / f"{pid}.jpg",
                                                                            quality=VEST_JPEG_QUALITY)
        rows.append({"id": pid, "source": str(p), "session": f"extra-{args.tag}",
                     "block": f"extra-{args.tag}-b{n // BLOCK:02d}", "split": "extra",
                     "keeper": False, "view": "resize640"})

    manifest = sel / "manifest.jsonl"
    old = [r for r in read_jsonl(manifest) if r["id"] not in {r["id"] for r in rows}] if manifest.exists() else []
    with open(manifest, "w") as f:
        for r in old + rows:
            f.write(json.dumps(r) + "\n")
    extra = sel / "extra.txt"
    ids = (extra.read_text().split() if extra.exists() else [])
    ids += [r["id"] for r in rows if r["id"] not in ids]
    extra.write_text("".join(i + "\n" for i in ids))

    notes = []
    with open(args.set_dir / "questions.csv", newline="", encoding="utf-8") as f:
        for q in csv.DictReader(f):
            notes.append({"id": f"x{args.tag}_{Path(q['photo_file']).stem}", "question": q["question"],
                          "reference": q["expected"]})
    with open(labels / f"extra_{args.tag}_notes.jsonl", "w", encoding="utf-8") as f:
        for r in notes:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} photos -> views/x{args.tag}_*.jpg; {len(ids)} in extra.txt; "
          f"{len(notes)} reference notes -> {labels / f'extra_{args.tag}_notes.jsonl'}")


if __name__ == "__main__":
    main()
