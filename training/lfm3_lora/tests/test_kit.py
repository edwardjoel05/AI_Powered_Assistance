import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image  # noqa: E402

import check_labels  # noqa: E402
import common  # noqa: E402
import select_frames as sf  # noqa: E402


def frames(n, session="session0001", every=1.0, keepers=()):
    return [{"id": f"s{i}", "session": session, "run_seconds": i * every, "sharpness": 100.0 + i,
             "keeper": i in keepers} for i in range(n)]


def test_split_by_block_never_splits_a_block():
    fs = frames(600)  # 10 minutes at 1/s
    sf.split_by_block(fs, block_minutes=3, test_fraction=0.15, seed=1)
    for block in {f["block"] for f in fs}:
        assert len({f["split"] for f in fs if f["block"] == block}) == 1
    test = sum(f["split"] == "test" for f in fs)
    assert 0 < test < 300


def test_thin_evenly_keeps_keepers_and_hits_target():
    fs = frames(100, keepers={3, 97})
    out = sf.thin_evenly(fs, 20)
    assert len(out) == 20
    assert {"s3", "s97"} <= {f["id"] for f in out}


def test_warmup_static_is_skipped():
    fs = frames(30)
    assert [f["id"] for f in sf.drop_warmup(fs, 20)][0] == "s20"


def test_blur_filter_keeps_keepers():
    fs = frames(10, keepers={0})
    for f in fs:
        f["sharpness"] = 10.0  # all below the floor
    out = sf.drop_blurry(fs, quantile=0.25, floor=40)
    assert [f["id"] for f in out] == ["s0"]


def test_near_duplicates_dropped_but_new_views_kept():
    a = Image.new("L", (90, 80))
    a.paste(255, (0, 0, 45, 80))           # left half white
    b = a.transpose(Image.FLIP_LEFT_RIGHT)  # a clearly different view
    hashes = {"s0": sf.dhash(a), "s1": sf.dhash(a), "s2": sf.dhash(b)}
    out = sf.drop_near_duplicates(frames(3), hashes, max_bits=6)
    assert [f["id"] for f in out] == ["s0", "s2"]


def test_vest_view_crop_is_640_wide():
    img = Image.new("RGB", (1640, 1232))
    assert common.vest_view(img, "mode4").size == (640, 360)
    assert common.vest_view(img, "full").size == (640, 481)


def test_answer_rules():
    ok = [
        "A glass door is a few steps ahead of you, slightly to your right.",
        "I can't tell if those are steps or a ramp from here.",
        "The sign is too small to read from here.",
    ]
    for a in ok:
        assert check_labels.answer_problems(a) == [], a
    bad = {
        "The path ahead is clear.": "says something is clear",
        "It's safe to cross now.": "says something is safe",
        "The door is about 10 feet ahead.": "gives a distance in numbers",
        "Walk three steps forward.": "counts steps",
        "The image shows a hallway.": "talks about the photo, not the world",
        "There is probably a door ahead.": "guesses (say you can't tell instead)",
    }
    for a, why in bad.items():
        assert why in check_labels.answer_problems(a), a


def test_chat_example_matches_the_vest_layout():
    ex = common.chat_example("Where is the door?", "Ahead of you.", "views/x.jpg", seed="x")
    roles = [m["role"] for m in ex["prompt"]]
    assert roles == ["system", "user", "user"]
    assert ex["prompt"][0]["content"][0]["text"].startswith("You are the voice of a wearable device")
    assert ex["prompt"][1]["content"][0] == {"type": "image"}
    assert ex["prompt"][2]["content"][0]["text"] == "Where is the door?"
    assert ex["completion"][0]["content"][0]["text"] == "Ahead of you."
    # same seed -> same prompt (the time line in the system prompt is reproducible)
    assert ex == common.chat_example("Where is the door?", "Ahead of you.", "views/x.jpg", seed="x")
