"""Column names for the CSV files in data/, what each means, and a plain summary of them.

    python -m apa_local report      # prints the summary and writes data/summary.md

Files written by the assistant:
    latency_log.csv   one row per question asked in `run` or `text`
    bench.csv         one row per `bench` question
    replay.csv        one row per `replay` question (same photo, asked again)

Older files used shorter technical column names; they're still read (see OLD_NAMES).
"""

from __future__ import annotations

import csv
import platform
import statistics
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------- columns
# (name, meaning). The order here is the column order in the files.
LATENCY_COLUMNS = [
    ("time", "When the question was asked"),
    ("question", "What the speech-to-text heard (or what was typed)"),
    ("answer", "What the device said back"),
    ("handled_by", "llm = the AI model answered; command = a voice command like volume; "
                   "onboarding = the setup questions; fallback = the AI was unavailable"),
    ("command", "Which voice command, if handled_by is command"),
    ("wait_for_first_sound_s", "THE KEY NUMBER: seconds from letting go of the button until the device starts "
                               "speaking (empty when speech is off)"),
    ("wait_for_first_word_s", "Seconds from letting go of the button until the first sentence's text was ready; "
                              "speech starts after this (before Oct 31 2026 this was the key number, and it hid "
                              "the speech engine's own startup)"),
    ("wait_for_full_answer_s", "Seconds from letting go of the button until the whole answer was ready"),
    ("question_length_s", "How long the user spoke"),
    ("speech_to_text_s", "Seconds to turn the recording into text"),
    ("image_reading_s", "Seconds the AI model spent reading its input after release (mostly the photo; "
                        "near 0.1 when the photo was already read while the user was talking)"),
    ("tokens_read", "How many new tokens (word pieces) the model had to read; ~12 = photo already read, ~500 = photo read after release"),
    ("writing_speed_tok_per_s", "How fast the model wrote the answer, in tokens per second"),
    ("model_first_sentence_s", "Seconds from sending the question to the model until its first sentence"),
    ("model_total_s", "Seconds from sending the question to the model until it finished"),
    ("image_read_early", "True if the photo was fully read while the user was still talking"),
    ("image_sent", "True if a camera photo went with the question"),
    ("photo_file", "The exact photo the model saw, in data/frames/"),
]

BENCH_COLUMNS = [
    ("time", "When the test ran"),
    ("machine", "Computer name (e.g. Mac, ted-desktop = the Jetson)"),
    ("label", "Name given with --label, e.g. the model and power mode"),
    ("test_type", "new image = a fresh photo every question; no image = text only; "
                  "image read early = photo sent first, like pressing the button and talking"),
    ("image_width_px", "Photo width sent to the model"),
    ("question", "Test question"),
    ("answer", "Model's answer"),
    ("first_sentence_s", "Seconds until the first sentence (the wait the user would feel, minus speech-to-text)"),
    ("full_answer_s", "Seconds until the answer finished"),
    ("image_reading_s", "Seconds spent reading the prompt and photo"),
    ("tokens_read", "Tokens (word pieces) the model read; a photo is several hundred"),
    ("tokens_written", "Tokens in the answer"),
    ("writing_speed_tok_per_s", "Writing speed in tokens per second"),
    ("memory_total_mb", "Total RAM (Linux/Jetson only)"),
    ("memory_free_mb", "RAM still available during the test (Linux/Jetson only)"),
]

REPLAY_COLUMNS = [
    ("time", "When the replay ran"),
    ("machine", "Computer that answered this time"),
    ("label", "Name given with --label"),
    ("photo_file", "The saved photo used"),
    ("question", "The original question"),
    ("answer_before", "Answer when the question was first asked (e.g. on the Mac); for a test set, what is really in the photo"),
    ("answer_now", "Answer this time (e.g. on the Jetson)"),
    ("first_sentence_s", "Seconds until the first sentence this time"),
    ("full_answer_s", "Seconds until the answer finished"),
    ("image_reading_s", "Seconds spent reading the photo"),
    ("writing_speed_tok_per_s", "Writing speed in tokens per second"),
]

# Names used before Oct 25 2026, so older files still work.
OLD_NAMES = {
    "source": "handled_by", "frame_file": "photo_file", "audio_s": "question_length_s",
    "stt_s": "speech_to_text_s", "release_to_first_word_s": "wait_for_first_word_s",
    "release_to_reply_end_s": "wait_for_full_answer_s", "prompt_s": "image_reading_s",
    "prompt_tokens": "tokens_read", "tokens_per_s": "writing_speed_tok_per_s",
    "llm_first_sentence_s": "model_first_sentence_s", "llm_total_s": "model_total_s",
    "prewarmed": "image_read_early", "image": "image_sent", "host": "machine",
    "mode": "test_type", "width": "image_width_px", "total_s": "full_answer_s",
    "completion_tokens": "tokens_written", "mem_total_mb": "memory_total_mb",
    "mem_available_mb": "memory_free_mb", "original_answer": "answer_before",
    "new_answer": "answer_now",
}
OLD_TEST_TYPES = {"image": "new image", "text only": "no image", "image+prewarm": "image read early"}


def normalize(row: dict) -> dict:
    """Old column names and values -> current ones."""
    out = {OLD_NAMES.get(k, k): v for k, v in row.items()}
    if "test_type" in out:
        out["test_type"] = OLD_TEST_TYPES.get(out["test_type"], out["test_type"])
    return out


def read_rows(paths: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for p in paths:
        try:
            with p.open(newline="") as f:
                rows.extend(normalize(r) for r in csv.DictReader(f))
        except OSError:
            continue
    rows.sort(key=lambda r: r.get("time", ""))
    return rows


def _nums(rows: list[dict], key: str) -> list[float]:
    vals = []
    for r in rows:
        try:
            vals.append(float(r.get(key, "")))
        except ValueError:
            continue
    return vals


def _med(vals: list[float], unit: str = " s", digits: int = 2) -> str:
    return f"{statistics.median(vals):.{digits}f}{unit}" if vals else "-"


def _worst(vals: list[float], unit: str = " s") -> str:
    return f"{max(vals):.2f}{unit}" if vals else "-"


def _speed(rows: list[dict]) -> str:
    return _med(_nums(rows, "writing_speed_tok_per_s"), " tok/s", 0)


HANDLED_BY = {"llm": "AI answers", "command": "voice commands", "onboarding": "setup answers",
              "empty": "nothing heard", "fallback": "AI unavailable", "confirm": "yes/no confirmations"}


def _cell(text: str, width: int = 90) -> str:
    t = " ".join(str(text).split()).replace("|", "/")
    return t if len(t) <= width else t[: width - 1] + "…"


# ---------------------------------------------------------------------------- summary
def summarize(data_dir: Path, now: datetime | None = None) -> str:
    now = now or datetime.now()
    latency = read_rows(sorted(data_dir.glob("latency_log*.csv")) + sorted(data_dir.glob("old/latency_log*.csv")))
    bench = read_rows(sorted(data_dir.glob("bench*.csv")) + sorted(data_dir.glob("old/bench*.csv")))
    replay = read_rows(sorted(data_dir.glob("replay*.csv")) + sorted(data_dir.glob("old/replay*.csv")))
    lines = ["# Results summary",
             "",
             f"Made {now:%b %d %Y %I:%M %p} on {platform.node()} from the CSV files in `data/`.",
             "Times are in seconds. \"Typical\" is the median (half were faster, half slower); "
             "\"worst\" is the slowest.",
             ""]

    lines += ["## Questions you asked (`latency_log.csv`)", ""]
    if not latency:
        lines += ["No questions logged yet. Use `python -m apa_local run` or `text`.", ""]
    else:
        ai = [r for r in latency if r.get("handled_by") == "llm"]
        counts: dict[str, int] = {}
        for r in latency:
            counts[r.get("handled_by") or "?"] = counts.get(r.get("handled_by") or "?", 0) + 1
        early = [r for r in ai if str(r.get("image_read_early")) == "True"
                 or (r.get("tokens_read", "").isdigit() and int(r["tokens_read"]) < 60)]
        sound = _nums(ai, "wait_for_first_sound_s")
        wait_all = _nums(ai, "wait_for_first_word_s")
        wait_early = _nums(early, "wait_for_first_word_s")
        stt = _nums(latency, "speech_to_text_s")
        lines += [
            f"{len(latency)} logged: " + ", ".join(
                f"{n} {HANDLED_BY.get(k, k)}" for k, n in sorted(counts.items(), key=lambda kv: -kv[1])) + ".",
            "",
            "| | Questions timed | Typical | Worst |",
            "|---|---|---|---|",
            f"| Wait for first sound (AI answers, speech on) | {len(sound)} | {_med(sound)} | {_worst(sound)} |",
            f"| Wait for first sentence's text (AI answers) | {len(wait_all)} | {_med(wait_all)} | {_worst(wait_all)} |",
            f"| ...when the photo was read while talking | {len(wait_early)} | {_med(wait_early)} | {_worst(wait_early)} |",
            f"| Speech-to-text | {len(stt)} | {_med(stt)} | {_worst(stt)} |",
            f"| AI writing speed | | {_speed(ai)} | |",
            "",
            "Most recent AI answers (open the photo in `data/frames/` to check them):",
            "",
            "| When | Question | Answer | Wait | Photo |",
            "|---|---|---|---|---|",
        ]
        for r in ai[-10:]:
            wait = r.get("wait_for_first_sound_s") or r.get("wait_for_first_word_s") or ""
            lines.append(f"| {r.get('time', '')[11:16]} | {_cell(r.get('question', ''), 50)} | "
                         f"{_cell(r.get('answer', ''))} | {wait} | {r.get('photo_file', '')} |")
        lines.append("")

    lines += ["## Speed tests (`bench.csv`)", ""]
    if not bench:
        lines += ["No speed tests yet. Use `python -m apa_local bench --image photo.jpg`.", ""]
    else:
        lines += ["Runs where the server reused an already-read photo are left out of \"new image\" "
                  "rows, since a real camera frame is always new.", "",
                  "| Machine | Label | Test type | Runs | First sentence (typical / worst) | Photo reading | Writing speed |",
                  "|---|---|---|---|---|---|---|"]
        groups: dict[tuple, list[dict]] = {}
        for r in bench:
            groups.setdefault((r.get("machine", ""), r.get("label", ""), r.get("test_type", "")), []).append(r)
        for (machine, label, kind), rows in groups.items():
            # Runs that reused a cached photo (tiny tokens_read on a "new image" test) aren't real.
            if kind == "new image":
                rows = [r for r in rows if not (r.get("tokens_read", "").isdigit()
                                                and int(r["tokens_read"]) < 60)] or rows
            firsts = _nums(rows, "first_sentence_s")
            lines.append(f"| {machine} | {label or '(none)'} | {kind} | {len(rows)} | {_med(firsts)} / "
                         f"{_worst(firsts)} | {_med(_nums(rows, 'image_reading_s'))} | {_speed(rows)} |")
        lines.append("")

    lines += ["## Same photo, asked again (`replay.csv`)", ""]
    if not replay:
        lines += ["No replays yet. Use `python -m apa_local replay --log <other machine's latency_log.csv>`.", ""]
    else:
        lines += [f"First sentence: typical {_med(_nums(replay, 'first_sentence_s'))}, "
                  f"worst {_worst(_nums(replay, 'first_sentence_s'))}.", "",
                  "| Question | Before | Now | Photo |", "|---|---|---|---|"]
        for r in replay[-15:]:
            lines.append(f"| {_cell(r.get('question', ''), 45)} | {_cell(r.get('answer_before', ''), 70)} | "
                         f"{_cell(r.get('answer_now', ''), 70)} | {r.get('photo_file', '')} |")
        lines.append("")

    lines += ["## What the columns mean", "",
              "See \"What each column means\" in docs/REFERENCE.md, or `apa_local/report.py`.", ""]
    return "\n".join(lines)


def columns_markdown() -> str:
    """The column tables for docs/REFERENCE.md."""
    out = []
    for title, cols in (("`data/latency_log.csv`: every question asked in `run` or `text`", LATENCY_COLUMNS),
                        ("`data/bench.csv`: speed tests", BENCH_COLUMNS),
                        ("`data/replay.csv`: the same photos asked again", REPLAY_COLUMNS)):
        out += [f"**{title}**", "", "| Column | Meaning |", "|---|---|"]
        out += [f"| `{name}` | {meaning} |" for name, meaning in cols]
        out.append("")
    return "\n".join(out)
