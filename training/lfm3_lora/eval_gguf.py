"""Ask a running llama-server (the vest's real GGUF model) every test question.

Start the server the way the vest does, once without and once with the adapter:
  MODEL=lfm3-vl-2b PORT=8090 local_assistant/scripts/start_llm_server.sh            # base
  (add  --lora runs/.../lfm3-campus-lora.gguf  to the llama-server line)            # LoRA
then:
  python eval_gguf.py --name base --url http://127.0.0.1:8090
  python eval_gguf.py --name lora --url http://127.0.0.1:8090
  python eval_gguf.py --pair base lora     # blind A/B file for judging (see LABELING_README)
  python eval_gguf.py --tally base lora    # totals after the judge wrote verdicts_base_vs_lora.jsonl

Writes data/eval/<name>.jsonl (id, question, answer, reference, seconds).
"""
from __future__ import annotations

import argparse
import base64
import json
import random
import re
import time
import urllib.request
from pathlib import Path

from common import DATA, openai_messages, read_jsonl


def two_sentences(text: str) -> str:
    """The vest speaks at most two sentences (config.jetson.yaml llm.max_sentences)."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(parts[:2]).strip()


def ask(url: str, messages: list[dict]) -> str:
    body = json.dumps({"messages": messages, "max_tokens": 120, "temperature": 0.0,
                       "cache_prompt": False}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)["choices"][0]["message"]["content"] or ""


def run(name: str, url: str, data: Path, limit: int, labels: str = "test.jsonl") -> None:
    rows = read_jsonl(data / "labels" / labels)[: limit or None]
    out_dir = data / "eval"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as out:
        for i, r in enumerate(rows, 1):
            b64 = base64.b64encode((data / "views" / f"{r['id']}.jpg").read_bytes()).decode()
            t = time.time()
            answer = two_sentences(ask(url, openai_messages(r["question"], b64, seed=f"{r['id']}|{r['question']}")))
            out.write(json.dumps({"id": r["id"], "question": r["question"], "kind": r["kind"],
                                  "answer": answer, "reference": r["answer"],
                                  "seconds": round(time.time() - t, 2)}, ensure_ascii=False) + "\n")
            print(f"{i}/{len(rows)} {r['question']!r} -> {answer!r}")


def pair(a: str, b: str, data: Path) -> None:
    """Blind A/B rows: which model is 'A' is random per question; the key is kept apart."""
    ea = {(r["id"], r["question"]): r for r in read_jsonl(data / "eval" / f"{a}.jsonl")}
    eb = {(r["id"], r["question"]): r for r in read_jsonl(data / "eval" / f"{b}.jsonl")}
    rng = random.Random(5)
    rows, key = [], []
    for k in sorted(ea.keys() & eb.keys()):
        first, second = (a, b) if rng.random() < 0.5 else (b, a)
        src = {a: ea[k], b: eb[k]}
        rows.append({"id": k[0], "question": k[1], "reference": ea[k]["reference"],
                     "A": src[first]["answer"], "B": src[second]["answer"]})
        key.append({"id": k[0], "question": k[1], "A": first, "B": second})
    (data / "eval" / f"judge_{a}_vs_{b}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (data / "eval" / f"judge_{a}_vs_{b}.key.jsonl").write_text("".join(json.dumps(r) + "\n" for r in key))
    print(f"{len(rows)} pairs -> data/eval/judge_{a}_vs_{b}.jsonl (key in .key.jsonl; don't show it to the judge)")


def tally(a: str, b: str, data: Path) -> None:
    """Un-blind the judge's verdicts and total them per model and per question kind."""
    key = {(r["id"], r["question"]): r for r in read_jsonl(data / "eval" / f"judge_{a}_vs_{b}.key.jsonl")}
    kinds = {(r["id"], r["question"]): r["kind"] for r in read_jsonl(data / "eval" / f"{a}.jsonl")}
    wins = {a: 0, b: 0, "tie": 0}
    scores = {a: {"correct": 0, "useful": 0, "safe": 0}, b: {"correct": 0, "useful": 0, "safe": 0}}
    by_kind: dict[str, dict[str, int]] = {}
    verdicts = read_jsonl(data / "eval" / f"verdicts_{a}_vs_{b}.jsonl")
    for v in verdicts:
        k = key[(v["id"], v["question"])]
        winner = k[v["winner"]] if v["winner"] in ("A", "B") else "tie"
        wins[winner] += 1
        kind = by_kind.setdefault(kinds.get((v["id"], v["question"]), "?"), {a: 0, b: 0, "tie": 0})
        kind[winner] += 1
        for side in ("A", "B"):
            for m in scores[k[side]]:
                scores[k[side]][m] += int(v[side][m])
    n = len(verdicts)
    print(f"{n} questions judged. wins: {wins}")
    for model, s in scores.items():
        print(f"  {model}: " + ", ".join(f"{m} {s[m] / (2 * n):.0%}" for m in s))
    for kind, w in sorted(by_kind.items()):
        print(f"  {kind}: {w}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name")
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pair", nargs=2, metavar=("A", "B"))
    ap.add_argument("--tally", nargs=2, metavar=("A", "B"))
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--labels", default="test.jsonl",
                    help="questions + reference answers in data/labels/ (e.g. train-style.jsonl for a baseline look)")
    args = ap.parse_args()
    if args.tally:
        tally(*args.tally, args.data)
    elif args.pair:
        pair(*args.pair, args.data)
    elif args.name:
        run(args.name, args.url, args.data, args.limit, args.labels)
    else:
        ap.error("give --name or --pair")


if __name__ == "__main__":
    main()
