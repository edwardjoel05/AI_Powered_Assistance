import csv
import json
from pathlib import Path

from apa_local.__main__ import append_csv, timing_line
from apa_local.llm import LlmResult


def test_append_csv_moves_old_format_aside(tmp_path):
    path = tmp_path / "log.csv"
    append_csv(path, {"a": 1, "b": 2})
    append_csv(path, {"a": 3, "b": 4})
    assert list(csv.DictReader(path.open())) == [{"a": "1", "b": "2"}, {"a": "3", "b": "4"}]
    append_csv(path, {"a": 5, "b": 6, "answer": "hi"})  # new column
    assert list(csv.DictReader(path.open())) == [{"a": "5", "b": "6", "answer": "hi"}]
    old = list((tmp_path / "old").glob("log.old-*.csv"))
    assert len(old) == 1 and len(list(csv.DictReader(old[0].open()))) == 2


def test_timing_line_splits_reading_and_writing():
    r = LlmResult(text="x", first_sentence_s=6.5, total_s=6.9, prompt_tokens=316,
                  prompt_ms=6100, tokens_per_s=29.1)
    line = timing_line(r)
    assert "reading prompt 6.10s (316 tokens)" in line and "writing 29.1 tok/s" in line
    assert "reading" not in timing_line(LlmResult(text="x", total_s=1.0))


def test_bench_images_differ_so_server_cache_cannot_hit():
    import numpy as np

    from apa_local.__main__ import fresh_copy
    from apa_local.config import Config

    import base64

    import cv2

    rng = np.random.default_rng(1)
    frame = rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8)  # busy, like a real photo
    copies = [fresh_copy(frame, n, Config()) for n in range(1, 11)]
    decoded = [cv2.imdecode(np.frombuffer(base64.b64decode(c), np.uint8), cv2.IMREAD_COLOR).tobytes()
               for c in copies]
    assert len(set(decoded)) == 10  # still different after JPEG, which is what the server hashes



def test_save_frame_writes_and_prunes(tmp_path):
    import base64

    from apa_local.__main__ import save_frame
    from apa_local.config import Config

    cfg = Config()
    cfg.resolve = lambda p: tmp_path / p  # keep test files out of the repo
    cfg.debug.max_saved_frames = 3
    jpg = base64.b64encode(b"\xff\xd8fakejpeg\xff\xd9").decode()
    names = [save_frame(cfg, jpg) for _ in range(5)]
    files = sorted(p.name for p in (tmp_path / "data/frames").glob("*.jpg"))
    assert len(files) == 3 and files == sorted(names)[-3:]
    assert (tmp_path / "data/frames" / names[-1]).read_bytes() == base64.b64decode(jpg)
    assert save_frame(cfg, None) == ""
    cfg.debug.save_frames = False
    assert save_frame(cfg, jpg) == ""


def test_bench_prewarm_and_width_against_fake_server(tmp_path, capsys):
    import sys

    import cv2
    import numpy as np

    sys.path.insert(0, str(Path(__file__).parent))
    from test_llm import FakeServer

    from apa_local.__main__ import main

    server = FakeServer(["Clear path ahead. ", "Door on the right."],
                        timings={"prompt_n": 20, "predicted_per_second": 40.0, "prompt_ms": 100})
    try:
        img = tmp_path / "hall.jpg"
        cv2.imwrite(str(img), np.full((720, 1280, 3), 90, np.uint8))
        conf = tmp_path / "c.yaml"
        conf.write_text(f"llm:\n  base_url: {server.url}\nmemory:\n  profile_path: {tmp_path}/p.json\n")
        import apa_local.config as config_mod
        old = config_mod.PROJECT_DIR
        config_mod.PROJECT_DIR = tmp_path  # bench.csv goes to tmp
        try:
            main(["--config", str(conf), "bench", "--image", str(img), "--runs", "2",
                  "--prewarm", "--speak-s", "0", "--width", "448"])
        finally:
            config_mod.PROJECT_DIR = old
        out = capsys.readouterr().out
        assert "image read early" in out and "(images 448 px wide)" in out
        rows = list(csv.DictReader((tmp_path / "data/bench.csv").open()))
        assert {r["test_type"] for r in rows} == {"new image", "image read early"}
        assert {r["image_width_px"] for r in rows} == {"448"}
        warm_reqs = [r for r in server.requests if r["max_tokens"] == 1]
        assert len(warm_reqs) == 2  # one prewarm per image+prewarm run
        assert all(r["cache_prompt"] is True for r in warm_reqs)
        # the questions that follow a prewarm reuse its cache; plain image runs don't
        assert [r["cache_prompt"] for r in server.requests if r["max_tokens"] != 1 and r["max_tokens"] != 5] \
            .count(True) == 2
    finally:
        server.close()


def test_replay_reasks_logged_questions_on_saved_frames(tmp_path, capsys):
    import sys

    import cv2
    import numpy as np

    sys.path.insert(0, str(Path(__file__).parent))
    from test_llm import FakeServer

    import apa_local.config as config_mod
    from apa_local.__main__ import main

    mac = tmp_path / "mac_data"
    (mac / "frames").mkdir(parents=True)
    cv2.imwrite(str(mac / "frames" / "a.jpg"), np.full((360, 640, 3), 80, np.uint8))
    with (mac / "latency_log.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["question", "source", "frame_file", "answer"])
        w.writeheader()
        w.writerow({"question": "Where is the door?", "source": "llm", "frame_file": "a.jpg",
                    "answer": "On your right."})
        w.writerow({"question": "volume up", "source": "command", "frame_file": "", "answer": "Volume 70."})
        w.writerow({"question": "What's ahead?", "source": "llm", "frame_file": "missing.jpg", "answer": "x"})
    server = FakeServer(["The door is on your right."], timings={"prompt_ms": 1400, "prompt_n": 575})
    conf = tmp_path / "c.yaml"
    conf.write_text(f"llm:\n  base_url: {server.url}\n")
    old = config_mod.PROJECT_DIR
    config_mod.PROJECT_DIR = tmp_path
    try:
        main(["--config", str(conf), "replay", "--log", str(mac / "latency_log.csv"), "--label", "jetson"])
    finally:
        config_mod.PROJECT_DIR = old
        server.close()
    out = capsys.readouterr().out
    assert "1 logged frames missing" in out and "before: On your right." in out
    rows = list(csv.DictReader((tmp_path / "data/replay.csv").open()))
    assert len(rows) == 1
    # The input log used the old column names (frame_file, source); output uses the new ones.
    assert rows[0]["answer_now"] == "The door is on your right." and rows[0]["label"] == "jetson"
    assert rows[0]["answer_before"] == "On your right." and rows[0]["photo_file"] == "a.jpg"
    sent = [r for r in server.requests if r["max_tokens"] != 5]
    assert sent[0]["cache_prompt"] is False
    assert "Where is the door?" in json.dumps(sent[0]["messages"])


def test_save_frame_order_survives_clock_going_backwards(tmp_path, monkeypatch):
    import base64
    from datetime import datetime as real_datetime

    import apa_local.__main__ as m
    from apa_local.config import Config

    times = iter([real_datetime(2026, 10, 25, 21, 18, 10, 500000),
                  real_datetime(2026, 10, 25, 21, 18, 10, 264000),   # clock stepped back
                  real_datetime(2026, 10, 25, 21, 18, 10, 264000),
                  real_datetime(2026, 10, 25, 21, 18, 11, 0)])

    class FakeDatetime(real_datetime):
        @classmethod
        def now(cls, tz=None):
            return next(times)

    monkeypatch.setattr(m, "datetime", FakeDatetime)
    cfg = Config()
    cfg.resolve = lambda p: tmp_path / p
    cfg.debug.max_saved_frames = 3
    jpg = base64.b64encode(b"x").decode()
    names = [m.save_frame(cfg, jpg) for _ in range(4)]
    assert names == sorted(names)  # save order == sort order, despite the clock
    files = sorted(p.name for p in (tmp_path / "data/frames").glob("*.jpg"))
    assert files == names[-3:]  # the oldest was pruned, never the newest


def test_save_frame_after_old_style_names(tmp_path):
    import base64

    from apa_local.__main__ import save_frame
    from apa_local.config import Config

    cfg = Config()
    cfg.resolve = lambda p: tmp_path / p
    (tmp_path / "data/frames").mkdir(parents=True)
    (tmp_path / "data/frames" / "29991231-235959-999.jpg").write_bytes(b"old")  # older format, "future"
    name = save_frame(cfg, base64.b64encode(b"x").decode())
    assert name > "29991231-235959-999.jpg"


def test_replay_reads_test_photo_list_with_expected_answers(tmp_path, capsys):
    import sys

    import cv2
    import numpy as np

    sys.path.insert(0, str(Path(__file__).parent))
    from test_llm import FakeServer

    import apa_local.config as config_mod
    from apa_local.__main__ import main

    photos = tmp_path / "test_photos"
    photos.mkdir()
    cv2.imwrite(str(photos / "stairs.jpg"), np.full((360, 640, 3), 80, np.uint8))
    (photos / "questions.csv").write_text(
        "photo_file,question,expected\nstairs.jpg,Are there stairs?,\"Yes, stairs going up ahead.\"\n")
    server = FakeServer(["Yes, stairs ahead."], timings={"prompt_ms": 1200, "prompt_n": 600})
    conf = tmp_path / "c.yaml"
    conf.write_text(f"llm:\n  base_url: {server.url}\n")
    old = config_mod.PROJECT_DIR
    config_mod.PROJECT_DIR = tmp_path
    try:
        main(["--config", str(conf), "replay", "--log", str(photos / "questions.csv"),
              "--frames", str(photos), "--label", "web"])
    finally:
        config_mod.PROJECT_DIR = old
        server.close()
    assert "should say: Yes, stairs going up ahead." in capsys.readouterr().out
    rows = list(csv.DictReader((tmp_path / "data/replay.csv").open()))
    assert rows[0]["answer_before"] == "Yes, stairs going up ahead."
    assert rows[0]["answer_now"] == "Yes, stairs ahead."


def test_replay_sends_sharper_photo_for_text_questions(tmp_path, capsys):
    import base64
    import sys

    import cv2
    import numpy as np

    sys.path.insert(0, str(Path(__file__).parent))
    from test_llm import FakeServer

    import apa_local.config as config_mod
    from apa_local.__main__ import main

    photos = tmp_path / "test_photos"
    photos.mkdir()
    cv2.imwrite(str(photos / "p.jpg"), np.random.randint(0, 255, (720, 1280, 3), np.uint8))
    (photos / "questions.csv").write_text(
        "photo_file,question,expected\np.jpg,Can you read the sign?,x\np.jpg,Where's the door?,y\n")
    server = FakeServer(["Ok."])
    conf = tmp_path / "c.yaml"
    conf.write_text(f"llm:\n  base_url: {server.url}\n")
    old = config_mod.PROJECT_DIR
    config_mod.PROJECT_DIR = tmp_path
    try:
        main(["--config", str(conf), "replay", "--log", str(photos / "questions.csv"),
              "--frames", str(photos)])
    finally:
        config_mod.PROJECT_DIR = old
        server.close()
    widths = []
    for req in server.requests:
        for m in req["messages"]:
            for part in m["content"] if isinstance(m["content"], list) else []:
                if part.get("type") == "image_url":
                    b64 = part["image_url"]["url"].split(",", 1)[1]
                    img = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)
                    widths.append(img.shape[1])
    assert widths == [960, 640]
    assert "(sharper photo for reading)" in capsys.readouterr().out


def test_test_command_runs_a_named_set(tmp_path, capsys, monkeypatch):
    import sys

    import cv2
    import numpy as np

    sys.path.insert(0, str(Path(__file__).parent))
    from test_llm import FakeServer

    import apa_local.__main__ as main_mod
    import apa_local.config as config_mod

    sets = tmp_path / "test_sets"
    (sets / "setX").mkdir(parents=True)
    cv2.imwrite(str(sets / "setX" / "a.jpg"), np.full((360, 640, 3), 80, np.uint8))
    (sets / "setX" / "questions.csv").write_text("photo_file,question,expected\na.jpg,Where's the door?,Left.\n")
    monkeypatch.setattr(main_mod, "TEST_SETS", sets)
    server = FakeServer(["On your left."])
    conf = tmp_path / "c.yaml"
    conf.write_text(f"llm:\n  base_url: {server.url}\n")
    old = config_mod.PROJECT_DIR
    config_mod.PROJECT_DIR = tmp_path
    try:
        main_mod.main(["--config", str(conf), "test", "setX", "--label", "t1"])
    finally:
        config_mod.PROJECT_DIR = old
        server.close()
    assert "should say: Left." in capsys.readouterr().out
    rows = list(csv.DictReader((tmp_path / "data/replay.csv").open()))
    assert rows[0]["label"] == "t1" and rows[0]["answer_now"] == "On your left."


def test_every_test_set_is_well_formed():
    import sys
    sets = Path(__file__).resolve().parents[1] / "test_sets"
    sys.path.insert(0, str(sets.parent / "scripts"))
    from get_test_sets import SETS
    for name, photos in SETS.items():
        rows = list(csv.DictReader((sets / name / "questions.csv").open()))
        assert rows and all(r["question"] and r["expected"] for r in rows), name
        assert {r["photo_file"] for r in rows} <= set(photos), name


def test_test_sets_are_found_by_new_path_folder_name_and_old_name():
    from apa_local.test_sets import OLD_NAMES, ROOT, all_sets, set_folder, set_name
    assert all_sets() == ["detector/hazards", "dev/general_1", "dev/general_2", "dev/general_3",
                          "test/heldout_nov9"]
    for old, new in OLD_NAMES.items():
        assert set_name(old) == new
        assert set_name(new.rsplit("/", 1)[-1]) == new
        assert (set_folder(new) / "questions.csv").is_file()
        assert (set_folder(new) / "README.md").is_file()
    assert set_name("dev/general_1/") == "dev/general_1"
    assert set_folder("nonsense") == ROOT / "nonsense"
