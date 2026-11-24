"""Time how fast the vest's model starts talking, with and without the LoRA.

  # Mac: build the requests (the vest's exact messages, test photos at 640 px)
  python latency_probe.py --build probe_requests.json --photos 20
  # Jetson (plain python3, no packages): stream each request, time the first sentence
  python3 latency_probe.py --run probe_requests.json --url http://127.0.0.1:8081 --name base

The vest speaks sentence by sentence, so what the user feels is the time until the first
sentence is complete. Prints median / 90th percentile of first-sentence and total seconds,
and writes <name>_latency.json next to the requests file.
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import statistics
import time
import urllib.request
from pathlib import Path

QUESTIONS = ["What's in front of me?", "Is the path ahead clear?"]
SENTENCE_END = re.compile(r"[.!?](?:\s|$)")


def build(out: Path, photos: int) -> None:
    from common import DATA, openai_messages  # Mac only: the board's prompt code

    ids = (DATA / "selected" / "test.txt").read_text().split()[:: max(1, 132 // photos)][:photos]
    reqs = []
    for pid in ids:
        b64 = base64.b64encode((DATA / "views" / f"{pid}.jpg").read_bytes()).decode()
        for q in QUESTIONS:
            reqs.append({"id": pid, "question": q, "messages": openai_messages(q, b64, seed=f"{pid}|{q}")})
    out.write_text(json.dumps(reqs))
    print(f"{len(reqs)} requests -> {out}")


def ask(url: str, messages: list[dict]) -> tuple[float | None, float, str]:
    body = json.dumps({"messages": messages, "max_tokens": 120, "temperature": 0.0, "stream": True,
                       "cache_prompt": False}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    first, text = None, ""
    with urllib.request.urlopen(req, timeout=120) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            delta = json.loads(line[5:])["choices"][0].get("delta", {}).get("content") or ""
            text += delta
            if first is None and SENTENCE_END.search(text):
                first = time.time() - t0
    return first, time.time() - t0, text


def run(path: Path, url: str, name: str) -> None:
    reqs = json.loads(path.read_text())
    ask(url, reqs[0]["messages"])  # warm-up, not counted
    rows = []
    for i, r in enumerate(reqs, 1):
        first, total, text = ask(url, r["messages"])
        rows.append({"id": r["id"], "question": r["question"], "first_s": first, "total_s": total, "answer": text})
        print(f"{i}/{len(reqs)} first {first if first is None else round(first, 2)}s total {total:.2f}s  {text[:70]!r}")
    firsts = sorted(r["first_s"] if r["first_s"] is not None else r["total_s"] for r in rows)
    totals = sorted(r["total_s"] for r in rows)
    p90 = lambda xs: xs[min(len(xs) - 1, round(0.9 * (len(xs) - 1)))]
    print(f"{name}: first sentence median {statistics.median(firsts):.2f}s p90 {p90(firsts):.2f}s | "
          f"total median {statistics.median(totals):.2f}s p90 {p90(totals):.2f}s | "
          f"words median {statistics.median(len(r['answer'].split()) for r in rows)}")
    (path.parent / f"{name}_latency.json").write_text(json.dumps(rows, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--build", type=Path)
    ap.add_argument("--photos", type=int, default=20)
    ap.add_argument("--run", type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:8081")
    ap.add_argument("--name", default="run")
    a = ap.parse_args()
    if a.build:
        build(a.build, a.photos)
    elif a.run:
        run(a.run, a.url, a.name)
    else:
        ap.error("give --build or --run")


if __name__ == "__main__":
    main()
