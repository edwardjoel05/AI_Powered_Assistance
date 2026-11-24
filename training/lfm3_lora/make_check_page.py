"""A fact-check page for written labels: Ted marks each answer right or wrong.

  python make_check_page.py train-000.jsonl          # -> data/labels/check-train-000.html
  python make_check_page.py train-000.jsonl --kinds walking find   # only these kinds
  python make_check_page.py "train-fast-*.jsonl" train-000.jsonl --match "stairs?|curb|road" \
      --name hazards --per-page 100        # several files, only answers matching, in pages

Ted was at every spot, so he knows where the curb, the stairs and the doors really are;
the labeller only has the photo. Walking and find answers come first (where the style
rounds found most mistakes). "Download checks" saves check_<file>.json: for each answer,
ok / wrong / unsure and Ted's note. The labeller rewrites the wrong ones from his notes.
"""
from __future__ import annotations

import argparse
import html
import re

from common import DATA, read_jsonl

ORDER = {"walking": 0, "find": 1, "people": 2, "general": 3, "seating": 4, "reading": 5}

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Check answers</title>
<style>
:root{--bg:#fafaf7;--fg:#1d1d1b;--card:#fff;--line:#ddd;--ok:#1a7f37;--bad:#cf222e;--unsure:#9a6700;--muted:#666}
@media (prefers-color-scheme:dark){:root{--bg:#161616;--fg:#eee;--card:#222;--line:#3a3a3a;--ok:#3fb950;--bad:#f85149;--unsure:#d29922;--muted:#aaa}}
body{background:var(--bg);color:var(--fg);font:16px/1.45 system-ui,sans-serif;margin:0;padding:16px}
header{position:sticky;top:0;background:var(--bg);padding:8px 0;border-bottom:1px solid var(--line);z-index:1}
.q{background:var(--card);border:1px solid var(--line);border-left:6px solid var(--line);border-radius:10px;padding:12px;margin:16px 0;
   display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:16px}
.q.ok{border-left-color:var(--ok)}.q.wrong{border-left-color:var(--bad)}.q.unsure{border-left-color:var(--unsure)}
@media (max-width:800px){.q{grid-template-columns:1fr}}
img{width:100%;border-radius:6px}
.ask{font-weight:600}.kind{color:var(--muted);font-size:13px;margin-bottom:8px}
.ans{font-size:17px;margin:8px 0 12px}
.btns label{display:inline-block;border:2px solid var(--line);border-radius:8px;padding:6px 12px;margin:0 6px 6px 0;cursor:pointer}
.btns input{margin-right:6px}
.btns label:has(input[value=ok]:checked){border-color:var(--ok)}
.btns label:has(input[value=wrong]:checked){border-color:var(--bad)}
.btns label:has(input[value=unsure]:checked){border-color:var(--unsure)}
textarea{width:100%;box-sizing:border-box;min-height:44px;background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:6px}
button{font-size:16px;padding:8px 14px;border-radius:8px;border:1px solid var(--ok);background:var(--ok);color:#fff;cursor:pointer}
</style></head><body>
<header><b>Is this answer true to what was really there?</b> &middot; <span id="count"></span>
&nbsp;<button onclick="save()">Download checks</button>
<div class="kind">Judge facts only (left/right, stairs up or down, curbs, what's in the way). For a wrong
one, say what's actually there, e.g. "curb is ahead-right, stairs go down".</div></header>
__ITEMS__
<script>
const KEY='apa-check-__NAME__';
function load(){try{return JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){return {}}}
function store(s){try{localStorage.setItem(KEY,JSON.stringify(s))}catch(e){}}
function collect(){const out={};document.querySelectorAll('.q').forEach(q=>{
  const r=q.querySelector('input:checked');const note=q.querySelector('textarea').value.trim();
  q.className='q'+(r?' '+r.value:'');
  if(r||note)out[q.dataset.key]={verdict:r?r.value:null,note:note}});return out}
function refresh(){const s=collect();store(s);const n=document.querySelectorAll('.q').length;
  const done=Object.values(s).filter(v=>v.verdict).length;
  const bad=Object.values(s).filter(v=>v.verdict==='wrong').length;
  document.getElementById('count').textContent=done+' of '+n+' checked, '+bad+' wrong'}
function save(){const s=collect();const rows=[];document.querySelectorAll('.q').forEach(q=>{
  const v=s[q.dataset.key]||{};rows.push({id:q.dataset.id,question:q.dataset.question,
    answer:q.dataset.answer,verdict:v.verdict||null,note:v.note||''})});
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(rows,null,1)],{type:'application/json'}));
  a.download='check___NAME__.json';a.click()}
const saved=load();document.querySelectorAll('.q').forEach(q=>{const v=saved[q.dataset.key];if(!v)return;
  if(v.verdict){const r=q.querySelector('input[value="'+v.verdict+'"]');if(r)r.checked=true}
  q.querySelector('textarea').value=v.note||''});
document.addEventListener('input',refresh);refresh();
</script></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="labels files in data/labels/ (globs allowed), e.g. train-000.jsonl")
    ap.add_argument("--kinds", nargs="*", help="only these question kinds")
    ap.add_argument("--match", help="only answers matching this regex (case-insensitive)")
    ap.add_argument("--name", help="page name (default: the file name)")
    ap.add_argument("--per-page", type=int, default=0, help="split into pages of this many answers")
    args = ap.parse_args()
    labels = DATA / "labels"
    rows = [r for f in args.files for p in sorted(labels.glob(f)) for r in read_jsonl(p)]
    if args.kinds:
        rows = [r for r in rows if r["kind"] in args.kinds]
    if args.match:
        rows = [r for r in rows if re.search(args.match, r["answer"], re.I)]
    rows.sort(key=lambda r: (ORDER.get(r["kind"], 9), r["id"]))
    name = args.name or args.files[0].removesuffix(".jsonl")
    size = args.per_page or len(rows) or 1
    for k in range(0, max(len(rows), 1), size):
        page = f"{name}-{k // size + 1}" if args.per_page else name
        write_page(labels, page, rows[k:k + size])


def write_page(labels, name: str, rows: list[dict]) -> None:
    items = []
    for i, r in enumerate(rows):
        e = {k: html.escape(str(r[k])) for k in ("id", "question", "answer", "kind")}
        btns = "".join(f'<label><input type="radio" name="q{i}" value="{v}">{t}</label>'
                       for v, t in (("ok", "Right"), ("wrong", "Wrong"), ("unsure", "Not sure")))
        items.append(
            f'<div class="q" data-key="{e["id"]}|{e["question"]}" data-id="{e["id"]}" '
            f'data-question="{e["question"]}" data-answer="{e["answer"]}">'
            f'<img loading="lazy" src="../views/{e["id"]}.jpg" alt="photo {e["id"]}">'
            f'<div><div class="ask">{i + 1}. “{e["question"]}”</div>'
            f'<div class="kind">{e["kind"]} &middot; {e["id"]}</div>'
            f'<div class="ans">{e["answer"]}</div><div class="btns">{btns}</div>'
            f'<textarea placeholder="if wrong: what is really there?"></textarea></div></div>')
    out = labels / f"check-{name}.html"
    out.write_text(PAGE.replace("__NAME__", html.escape(name)).replace("__ITEMS__", "\n".join(items)),
                   encoding="utf-8")
    print(f"{out}  ({len(rows)} answers)")


if __name__ == "__main__":
    main()
