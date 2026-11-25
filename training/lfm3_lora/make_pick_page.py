"""Build pick.html from round1.jsonl (or pick<N>.html from round<N>.jsonl with --round N)
so Ted can choose the best candidate answer per question.

  python make_pick_page.py            # writes data/labels/pick.html; open it in a browser

The three answers are shown in a shuffled order without their style names, so the pick
is about the answer, not the label. "Download picks" saves round1_picks.json (style,
answer and Ted's note for each question); give that file to the labelling session.
"""
from __future__ import annotations

import argparse
import html
import random

from common import DATA, read_jsonl

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pick answers</title>
<style>
:root{--bg:#fafaf7;--fg:#1d1d1b;--card:#fff;--line:#ddd;--pick:#1f6feb;--muted:#666}
@media (prefers-color-scheme:dark){:root{--bg:#161616;--fg:#eee;--card:#222;--line:#3a3a3a;--pick:#58a6ff;--muted:#aaa}}
body{background:var(--bg);color:var(--fg);font:16px/1.45 system-ui,sans-serif;margin:0;padding:16px}
header{position:sticky;top:0;background:var(--bg);padding:8px 0;border-bottom:1px solid var(--line);z-index:1}
.q{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;margin:16px 0;
   display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:16px}
@media (max-width:800px){.q{grid-template-columns:1fr}}
img{width:100%;border-radius:6px}
.ask{font-weight:600;margin-bottom:8px}.kind{color:var(--muted);font-size:13px}
label{display:block;border:2px solid var(--line);border-radius:8px;padding:8px 10px;margin:6px 0;cursor:pointer}
label:has(input:checked){border-color:var(--pick)}
input[type=radio]{margin-right:8px}
textarea{width:100%;box-sizing:border-box;min-height:40px;margin-top:6px;background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:6px}
button{font-size:16px;padding:8px 14px;border-radius:8px;border:1px solid var(--pick);background:var(--pick);color:#fff;cursor:pointer}
</style></head><body>
<header><b>Pick the answer you'd want the vest to say</b> &middot; <span id="count"></span>
&nbsp;<button onclick="save()">Download picks</button>
<div class="kind">Optional: write why in the note box (e.g. "too long", "say the door first").
Picks are kept in this browser if you close the page.</div></header>
__ITEMS__
<script>
const KEY='apa-round__ROUND__-picks';
function load(){try{return JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){return {}}}
function store(s){try{localStorage.setItem(KEY,JSON.stringify(s))}catch(e){}}
function collect(){const out={};document.querySelectorAll('.q').forEach(q=>{
  const r=q.querySelector('input:checked');const note=q.querySelector('textarea').value.trim();
  if(r||note)out[q.dataset.key]={style:r?r.value:null,note:note};});return out}
function refresh(){const s=collect();store(s);const n=document.querySelectorAll('.q').length;
  const done=Object.values(s).filter(v=>v.style).length;document.getElementById('count').textContent=done+' of '+n+' picked'}
function save(){const s=collect();const rows=[];document.querySelectorAll('.q').forEach(q=>{
  const v=s[q.dataset.key]||{};const r=q.querySelector('input:checked');
  rows.push({id:q.dataset.id,question:q.dataset.question,picked_style:v.style||null,
    picked_answer:r?r.dataset.answer:null,note:v.note||''})});
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(rows,null,1)],{type:'application/json'}));
  a.download='round__ROUND___picks.json';a.click()}
const saved=load();document.querySelectorAll('.q').forEach(q=>{const v=saved[q.dataset.key];if(!v)return;
  if(v.style){const r=q.querySelector('input[value="'+CSS.escape(v.style)+'"]');if(r)r.checked=true}
  q.querySelector('textarea').value=v.note||''});
document.addEventListener('input',refresh);refresh();
</script></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=1, help="reads round<N>.jsonl")
    n = ap.parse_args().round
    labels = DATA / "labels"
    rows = read_jsonl(labels / f"round{n}.jsonl")
    rng = random.Random(1)
    items = []
    for i, r in enumerate(rows):
        cands = list(r["candidates"])
        rng.shuffle(cands)
        key = f"{r['id']}|{r['question']}"
        opts = "".join(
            f'<label><input type="radio" name="q{i}" value="{html.escape(c["style"])}" '
            f'data-answer="{html.escape(c["answer"])}">{html.escape(c["answer"])}</label>'
            for c in cands)
        items.append(
            f'<div class="q" data-key="{html.escape(key)}" data-id="{html.escape(r["id"])}" '
            f'data-question="{html.escape(r["question"])}">'
            f'<img loading="lazy" src="../views/{html.escape(r["id"])}.jpg" alt="photo {html.escape(r["id"])}">'
            f'<div><div class="ask">{i + 1}. “{html.escape(r["question"])}”</div>'
            f'<div class="kind">{html.escape(r["kind"])} &middot; {html.escape(r["id"])}</div>{opts}'
            f'<textarea placeholder="note (optional)"></textarea></div></div>')
    out = labels / ("pick.html" if n == 1 else f"pick{n}.html")
    page = PAGE.replace("__ROUND__", str(n)).replace("__ITEMS__", "\n".join(items))
    out.write_text(page.replace("<b>Pick the answer", f"<b>Round {n}: pick the answer"), encoding="utf-8")
    print(f"{out}  ({len(rows)} questions)")


if __name__ == "__main__":
    main()
