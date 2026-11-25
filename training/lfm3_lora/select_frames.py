"""Pick the photos to label from the raw campus capture.

  python select_frames.py data/raw/session0001 data/raw/session0002 ... [--target 600]

Steps: drop blurry frames (keepers always stay), drop near-duplicates of the frame
before (standing still), then thin evenly in time to --target. The split is by
**time block** (default 3 minutes of walking), so two nearly identical frames can never
end up one in train and one in test.

Writes (under data/):
  views/<id>.jpg          what the vest's model sees (camera-mode crop, 640 wide, q75)
  selected/train.txt      photo ids to label for training
  selected/test.txt       photo ids kept for the final comparison (never trained on)
  selected/manifest.jsonl one row per selected photo: id, source, block, sharpness, keeper, split
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from common import DATA, DEFAULT_VIEW, VEST_JPEG_QUALITY, VIEWS, vest_view


def dhash(image, size: int = 8) -> int:
    """64-bit difference hash: near-identical photos differ in only a few bits."""
    small = image.convert("L").resize((size + 1, size))
    px = list(small.tobytes())
    bits = 0
    for row in range(size):
        for col in range(size):
            left = px[row * (size + 1) + col]
            right = px[row * (size + 1) + col + 1]
            bits = (bits << 1) | (left > right)
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def load_frames(sessions: list[Path]) -> list[dict]:
    frames = []
    for s in sessions:
        for meta in sorted(s.glob("*.json")):
            jpg = meta.with_suffix(".jpg")
            if not jpg.exists():
                continue
            rec = json.loads(meta.read_text())
            frames.append({
                "id": f"{s.name.replace('session', 's')}_{meta.stem}",
                "source": str(jpg),
                "session": s.name,
                "run_seconds": float(rec.get("run_seconds", 0.0)),
                "sharpness": float(rec.get("sharpness", 0.0)),
                "keeper": bool(rec.get("keeper", False)),
            })
    return frames


def drop_warmup(frames: list[dict], seconds: float) -> list[dict]:
    """The camera gives coloured static for ~17 s after it starts (seen Nov 24). Static
    scores as very *sharp*, so it must go before the blur filter."""
    return [f for f in frames if f["run_seconds"] >= seconds]


def drop_blurry(frames: list[dict], quantile: float, floor: float) -> list[dict]:
    """Per session, drop frames below max(floor, the session's `quantile` sharpness)."""
    out = []
    for session in sorted({f["session"] for f in frames}):
        group = [f for f in frames if f["session"] == session]
        scores = sorted(f["sharpness"] for f in group)
        cut = max(floor, scores[int(quantile * (len(scores) - 1))] if scores else 0.0)
        out += [f for f in group if f["keeper"] or f["sharpness"] >= cut]
    return out


def drop_near_duplicates(frames: list[dict], hashes: dict[str, int], max_bits: int,
                         window: int = 8) -> list[dict]:
    """Walk in time order; skip a frame that looks like one of the last few kept."""
    kept: list[dict] = []
    for f in sorted(frames, key=lambda f: (f["session"], f["run_seconds"])):
        recent = [k for k in kept[-window:] if k["session"] == f["session"]]
        if f["keeper"] or all(hamming(hashes[f["id"]], hashes[k["id"]]) > max_bits for k in recent):
            kept.append(f)
    return kept


def thin_evenly(frames: list[dict], target: int) -> list[dict]:
    """Keep every keeper, then spread the rest evenly in time up to `target`."""
    if len(frames) <= target:
        return frames
    keepers = [f for f in frames if f["keeper"]]
    rest = [f for f in frames if not f["keeper"]]
    room = max(0, target - len(keepers))
    step = len(rest) / room if room else float("inf")
    picked = [rest[int(i * step)] for i in range(room)]
    return sorted(keepers + picked, key=lambda f: (f["session"], f["run_seconds"]))


def split_by_block(frames: list[dict], block_minutes: float, test_fraction: float,
                   seed: int) -> None:
    for f in frames:
        f["block"] = f"{f['session']}-b{int(f['run_seconds'] // (block_minutes * 60)):03d}"
    blocks = sorted({f["block"] for f in frames})
    random.Random(seed).shuffle(blocks)
    sizes = {b: sum(f["block"] == b for f in frames) for b in blocks}
    goal, test_blocks, n = test_fraction * len(frames), set(), 0
    for b in blocks:
        if n >= goal:
            break
        test_blocks.add(b)
        n += sizes[b]
    for f in frames:
        f["split"] = "test" if f["block"] in test_blocks else "train"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sessions", nargs="+", type=Path)
    ap.add_argument("--target", type=int, default=600)
    ap.add_argument("--test-fraction", type=float, default=0.15)
    ap.add_argument("--block-minutes", type=float, default=3.0)
    ap.add_argument("--warmup-seconds", type=float, default=20.0,
                    help="skip the start of each session (camera static)")
    ap.add_argument("--blur-quantile", type=float, default=0.25,
                    help="drop the blurriest this share of each session")
    ap.add_argument("--blur-floor", type=float, default=40.0, help="always drop below this sharpness")
    ap.add_argument("--dup-bits", type=int, default=6, help="hashes this close count as the same view")
    ap.add_argument("--view", choices=sorted(VIEWS), default=DEFAULT_VIEW)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=DATA)
    ap.add_argument("--add", action="store_true",
                    help="keep the existing selection and add photos from new sessions only")
    ap.add_argument("--force", action="store_true", help="replace an existing selection")
    args = ap.parse_args()

    from PIL import Image

    manifest = args.out / "selected" / "manifest.jsonl"
    previous: list[dict] = []
    if manifest.exists():
        if args.add:
            previous = [json.loads(line) for line in manifest.read_text().splitlines() if line]
            done = {f["session"] for f in previous}
            args.sessions = [s for s in args.sessions if s.name not in done]
            print(f"keeping {len(previous)} selected photos; new sessions: "
                  f"{[s.name for s in args.sessions] or 'none'}")
        elif not args.force:
            raise SystemExit(f"{manifest} exists (labels may already use it). "
                             "Use --add for new sessions, or --force to start over.")

    frames = load_frames(args.sessions)
    print(f"{len(frames)} frames in {len(args.sessions)} session(s)")
    frames = drop_warmup(frames, args.warmup_seconds)
    print(f"{len(frames)} after skipping the first {args.warmup_seconds:g} s of each session")
    frames = drop_blurry(frames, args.blur_quantile, args.blur_floor)
    print(f"{len(frames)} after the blur filter")
    hashes = {}
    for f in frames:
        with Image.open(f["source"]) as im:
            hashes[f["id"]] = dhash(vest_view(im, args.view))
    frames = drop_near_duplicates(frames, hashes, args.dup_bits)
    print(f"{len(frames)} after removing near-duplicates")
    frames = thin_evenly(frames, args.target)
    split_by_block(frames, args.block_minutes, args.test_fraction, args.seed)

    views = args.out / "views"
    sel = args.out / "selected"
    views.mkdir(parents=True, exist_ok=True)
    sel.mkdir(parents=True, exist_ok=True)
    for f in frames:
        f["view"] = args.view
        with Image.open(f["source"]) as im:
            vest_view(im, args.view).save(views / f"{f['id']}.jpg", quality=VEST_JPEG_QUALITY)
    frames = previous + frames
    for split in ("train", "test"):
        ids = [f["id"] for f in frames if f["split"] == split]
        (sel / f"{split}.txt").write_text("".join(i + "\n" for i in ids))
        print(f"{split}: {len(ids)} photos in {len({f['block'] for f in frames if f['split'] == split})} blocks")
    with open(sel / "manifest.jsonl", "w") as out:
        for f in frames:
            out.write(json.dumps(f) + "\n")
    print(f"views in {views}, lists in {sel}")


if __name__ == "__main__":
    main()
