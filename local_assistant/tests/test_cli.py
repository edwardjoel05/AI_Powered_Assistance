import csv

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
