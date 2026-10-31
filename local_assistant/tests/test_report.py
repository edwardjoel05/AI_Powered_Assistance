import csv
from datetime import datetime

from apa_local.__main__ import result_row
from apa_local.assistant import Reply
from apa_local.llm import LlmResult
from apa_local.report import (BENCH_COLUMNS, LATENCY_COLUMNS, REPLAY_COLUMNS, columns_markdown,
                              normalize, summarize)


def _write(path, rows):
    with path.open("w", newline="") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def test_old_names_are_translated():
    old = {"source": "llm", "frame_file": "a.jpg", "release_to_first_word_s": "0.6",
           "mode": "image+prewarm", "new_answer": "x"}
    new = normalize(old)
    assert new == {"handled_by": "llm", "photo_file": "a.jpg", "wait_for_first_word_s": "0.6",
                   "test_type": "image read early", "answer_now": "x"}


def test_latency_row_matches_documented_columns():
    reply = Reply("Door on your right.", "llm",
                  llm=LlmResult(text="Door on your right.", first_sentence_s=0.4, total_s=0.6,
                                prompt_tokens=12, prompt_ms=100, tokens_per_s=21.0))
    row = result_row("Where's the door?", reply, "f.jpg", True, audio_s=2.0, stt_s=0.2,
                     release_to_first_word=0.6, release_to_end=0.8, prewarmed=True)
    assert list(row) == [c for c, _ in LATENCY_COLUMNS]
    assert row["question"] == "Where's the door?" and row["answer"] == "Door on your right."
    assert row["wait_for_first_word_s"] == 0.6 and row["tokens_read"] == 12


def test_every_column_is_documented():
    md = columns_markdown()
    for cols in (LATENCY_COLUMNS, BENCH_COLUMNS, REPLAY_COLUMNS):
        for name, meaning in cols:
            assert f"`{name}`" in md and meaning
    assert len({c for c, _ in LATENCY_COLUMNS}) == len(LATENCY_COLUMNS)


def test_summary_reads_old_and_new_files(tmp_path):
    # Old-style log (as on Ted's Mac before Oct 25 evening) plus a new-style one.
    (tmp_path / "old").mkdir()
    _write(tmp_path / "old" / "latency_log.old-20261025-195034.csv", [
        {"time": "2026-10-25T19:51:15", "question": "How do I get out?", "source": "llm",
         "release_to_first_word_s": "0.51", "stt_s": "0.26", "frame_file": "a.jpg",
         "answer": "Door on the right.", "prompt_tokens": "12", "tokens_per_s": "37.6"}])
    _write(tmp_path / "latency_log.csv", [
        {"time": "2026-10-25T20:00:00", "question": "volume up", "answer": "Volume 70 percent.",
         "handled_by": "command", "speech_to_text_s": "0.2"},
        {"time": "2026-10-25T20:01:00", "question": "What's ahead?", "answer": "A bed | white sheets.",
         "handled_by": "llm", "wait_for_first_word_s": "0.79", "speech_to_text_s": "0.24",
         "tokens_read": "575", "photo_file": "b.jpg", "writing_speed_tok_per_s": "38.0"}])
    _write(tmp_path / "bench.csv", [
        {"host": "ted-desktop", "label": "jetson-25w", "mode": "image", "first_sentence_s": "1.88",
         "prompt_tokens": "575", "prompt_s": "1.40", "tokens_per_s": "21.2"},
        {"host": "ted-desktop", "label": "jetson-25w", "mode": "image", "first_sentence_s": "0.07",
         "prompt_tokens": "12", "prompt_s": "0.04", "tokens_per_s": "21.0"},  # cached, not real
        {"host": "ted-desktop", "label": "jetson-25w", "mode": "image+prewarm",
         "first_sentence_s": "0.61", "prompt_tokens": "12", "prompt_s": "0.10", "tokens_per_s": "20.5"}])
    text = summarize(tmp_path, now=datetime(2026, 10, 25, 21, 30))
    assert "3 logged: 2 AI answers, 1 voice commands." in text
    assert "| Wait for first sentence's text (AI answers) | 2 | 0.65 s | 0.79 s |" in text
    assert "| Wait for first sound (AI answers, speech on) | 0 |" in text  # old files: no column yet
    assert "A bed / white sheets." in text  # table-safe
    assert "| ted-desktop | jetson-25w | new image | 1 | 1.88 s / 1.88 s | 1.40 s | 21 tok/s |" in text
    assert "image read early | 1 | 0.61 s" in text
    assert "No replays yet" in text


def test_summary_with_no_data(tmp_path):
    text = summarize(tmp_path)
    assert "No questions logged yet" in text and "No speed tests yet" in text


def test_readme_column_tables_match_code():
    from pathlib import Path

    readme = (Path(__file__).resolve().parents[1] / "docs" / "REFERENCE.md").read_text(encoding="utf-8")
    assert columns_markdown() in readme, "docs/REFERENCE.md column tables are stale: regenerate from report.columns_markdown()"
