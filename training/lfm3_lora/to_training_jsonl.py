"""Turn the checked labels into training files in the vest's exact message layout.

  python to_training_jsonl.py            # data/sft/{train,val,test}.jsonl
  python to_training_jsonl.py --show 1   # also print one example

Validation = about 10% of the train *time blocks* (not single photos), for the
training-loss curve. Test = the separate test photos, for the final comparison only.
Image paths are written relative to the data folder so the folder can be copied to the
GPU server as is.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

from common import DATA, chat_example, read_jsonl

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--val-fraction", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--show", type=int, default=0, help="print this many formatted examples")
    ap.add_argument("--skip-check", action="store_true")
    args = ap.parse_args()

    if not args.skip_check:
        rc = subprocess.run([sys.executable, str(HERE / "check_labels.py"), "--data", str(args.data)]).returncode
        if rc:
            print("check_labels.py found problems; fix them first (or --skip-check)")
            return rc

    labels = args.data / "labels"
    manifest = {r["id"]: r for r in read_jsonl(args.data / "selected" / "manifest.jsonl")}
    train = [r for f in sorted(labels.glob("train-*.jsonl")) for r in read_jsonl(f)]
    test = read_jsonl(labels / "test.jsonl") if (labels / "test.jsonl").exists() else []

    blocks = sorted({manifest[r["id"]]["block"] for r in train})
    random.Random(args.seed).shuffle(blocks)
    val_blocks = set(blocks[:max(1, round(args.val_fraction * len(blocks)))]) if len(blocks) > 1 else set()

    out = {"train": [], "val": [], "test": []}
    for r in train:
        split = "val" if manifest[r["id"]]["block"] in val_blocks else "train"
        out[split].append((r, split))
    out["test"] = [(r, "test") for r in test]

    sft = args.data / "sft"
    sft.mkdir(exist_ok=True)
    for split, rows in out.items():
        with open(sft / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r, _ in rows:
                ex = chat_example(r["question"], r["answer"], f"views/{r['id']}.jpg",
                                  seed=f"{r['id']}|{r['question']}")
                ex.update(id=r["id"], kind=r["kind"])
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        print(f"{split}: {len(rows)} examples on {len({r['id'] for r, _ in rows})} photos -> {sft / (split + '.jsonl')}")

    for line in (sft / "train.jsonl").read_text().splitlines()[:args.show]:
        print(json.dumps(json.loads(line), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
