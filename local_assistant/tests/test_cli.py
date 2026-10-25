import csv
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
    old = list(tmp_path.glob("log.old-*.csv"))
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
        assert "image+prewarm" in out and "(images 448 px wide)" in out
        rows = list(csv.DictReader((tmp_path / "data/bench.csv").open()))
        assert {r["mode"] for r in rows} == {"image", "image+prewarm"}
        assert {r["width"] for r in rows} == {"448"}
        warm_reqs = [r for r in server.requests if r["max_tokens"] == 1]
        assert len(warm_reqs) == 2  # one prewarm per image+prewarm run
        assert all(r["cache_prompt"] is True for r in warm_reqs)
        # the questions that follow a prewarm reuse its cache; plain image runs don't
        assert [r["cache_prompt"] for r in server.requests if r["max_tokens"] != 1 and r["max_tokens"] != 5] \
            .count(True) == 2
    finally:
        server.close()
