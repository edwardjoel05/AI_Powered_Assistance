# LFM3-VL LoRA on campus photos

This folder teaches the vest's answer model (LFM3-VL-2B) to answer the way we want, using
campus photos from the vest camera and answers written by Claude in a style Ted picked.
The training is LoRA. The vest runs the adapter **merged** into the Q4_K_M model, so speed and
memory are unchanged.

- **What we did and what we found:** [RESULTS.md](RESULTS.md). r16 beat the base model 316 to
  22 on 396 blind test questions, and it is on the vest now.
- **Status and next steps:** [NEXT_STEPS.md](NEXT_STEPS.md).
- **The answer style:** [STYLE.md](STYLE.md).

Photos, labels and runs live in `data/` and `runs/`. Both are gitignored, because **the
photos show people who happened to be nearby**.
- Keep them on this Mac, the vest board and the training PC, and never publish them.
- If they go through OneDrive to reach the lab PC, delete them there afterwards.

## 1. Capture (vest board)

On the board (from the Mac: `ssh -o HostKeyAlias=jetson-second aditano@192.168.55.1`):

```bash
cd ~/AI_Powered_Assistance/V0.3
scripts/campus_mode.sh arm       # capture from the next power-on
scripts/campus_mode.sh on        # capture now and after every boot
scripts/campus_mode.sh status    # photos so far, battery, last log lines
scripts/campus_mode.sh off       # back to the normal vest
```

- About 20 s after it starts you hear **two rising beeps**: it's saving one photo per
  second at the full sensor (1640×1232).
- **Short press** of the button: save this view now as a "keeper" (one high beep).
- **Hold 3 s**: pause, e.g. somewhere private (one long low beep). Press again to resume.
- **Three low beeps**: a problem (camera lost, battery under 12%, disk nearly full).
- Photos go in `~/campus-photos/sessionNNNN/`, a new session after each start or reboot.
  At ~0.5 MB a photo, 2 hours ≈ 3.6 GB.

**Aim:** ~2,000–3,000 photos over 25+ different places (glass doors, stairs up and down,
ramps, curbs and crosswalks, bus stops and signs, the dining hall, the library, hallways,
parking, bike racks), indoors and out. Walk normally with the camera at chest height. Variety
of places matters more than the number of photos. Nov 24 gave 3,210 frames in two sessions.

## 2. Pick photos (Mac)

```bash
PY=/Users/tedjoel/Projects/AI_Powered_Assistance/local_assistant/.venv/bin/python
cd /Users/tedjoel/Projects/AI_Powered_Assistance-lfm3-lora/training/lfm3_lora
rsync -a -e 'ssh -o HostKeyAlias=jetson-second' aditano@192.168.55.1:campus-photos/ data/raw/
$PY select_frames.py data/raw/session*          # Nov 24: 468 train + 132 test photos
$PY add_extra_photos.py ../../local_assistant/test_sets/dev/general_3 --tag g3   # + 74 non-campus (train only)
```

- `select_frames.py` skips the first 20 s of each session (`--warmup-seconds`), because
  camera start-up static looks very sharp to the blur filter.
- The view is the full sensor (`full`, 640×481), matching the vest since Nov 23
  (`V0.3/config.yaml` camera 1640×1232). If the vest goes back to the 1280×720 crop, use
  `--view mode4`, **before labelling**: answers must only mention what's in the view the
  model will see.
- `--add` adds a later day's sessions without touching photos that are already labelled.
- **`general_3` is used for training now,** so it is no longer a fair test of the tuned model.

## 3. Labels (Claude sessions or parallel agents)

Point the labelling session at [`LABELING_README.md`](LABELING_README.md). The labellers read
`data/labels/STYLE.md` (a copy is in git as `STYLE.md`). **STYLE.md overrides
LABELING_README where they differ.**

1. **Style rounds** (what we did): `make_pick_page.py --round N` makes a pick page with 2–5
   candidate answers per question, and Ted's picks download as `roundN_picks.json`.
   - Two rounds over 40 photos: 4 very different styles first, then 3 variants of the
     winner.
   - Ted's picks, with his fact corrections, become `train-style.jsonl`.
2. **Bulk labels:** about 3 questions per photo.
   - Nov 24 used 8 parallel agents for the campus photos, 2 for the non-campus ones and 4 for
     the test photos.
   - Each agent got LABELING_README, STYLE.md and its own list of ids.
   - `photo_grid.py` makes 2×2 photo sheets so an agent can look at 4 photos at
     once.
3. **Rules:** `$PY check_labels.py` must print OK. It rejects numbers, "clear/safe"
   go-aheads, more than 2 sentences and "Heads up".
4. **Fact-check by Ted:** `make_check_page.py` makes a page with Right / Wrong / Not sure
   buttons and a note per answer.
   ```bash
   $PY make_check_page.py "train-fast-*.jsonl" train-000.jsonl --match "stairs?|curb|road|railing" \
       --name hazards --per-page 100       # -> data/labels/check-hazards-1.html, -2, -3
   $PY make_check_page.py test.jsonl --kinds walking find
   ```
   The answers marked wrong get rewritten from Ted's notes.
5. `$PY to_training_jsonl.py --show 1` → `data/sft/{train,val,test}.jsonl`. Then pack
   `data/` (sft + views + labels) and the code as a tgz for the training PC.

## 4. Train

**What we used:** the Windows lab PC (4× RTX Pro 6000, one GPU per run, ~11 min per run). It
has no remote access, so files move through OneDrive. The steps for a person are in
[`WINDOWS.txt`](WINDOWS.txt); the steps for a Claude session on that PC are in
[`LAB_PC_README.md`](LAB_PC_README.md). In short:

```powershell
tar xzf lfm3-lora-data-v2-2026-11-24.tgz; cd lfm3_lora
powershell -ExecutionPolicy Bypass -File setup_windows.ps1        # once
$env:HF_HOME = "$PWD\hf"; $env:CUDA_VISIBLE_DEVICES = "0"
.\venv\Scripts\python.exe train_lora.py --data data --out runs\r16
# zip runs\r16 (adapter + logs, no checkpoint-* folders) to OneDrive
```

- `train_lora.py` prints what the loss is computed on. It must be exactly the answer text.
- It evaluates every 20 steps, keeps the best checkpoint and stops after 3 evaluations
  without improvement.
- The model is pinned to one revision (`--revision`). Don't run `pip install -U`, because
  newer remote code breaks it.

**On a Linux GPU server instead** (e.g. ecegpu01, needs campus network or VPN; unreachable on
Nov 24):

```bash
scp -r ../lfm3_lora ecegpu01.villanova.edu:apa-lora-kit
ssh ecegpu01.villanova.edu 'bash apa-lora-kit/setup_server.sh'    # once: venv, model, load test
ssh ecegpu01.villanova.edu
  source ~/apa-lora/venv/bin/activate; export HF_HOME=~/apa-lora/hf; cd apa-lora-kit
  python train_lora.py --data data --out runs/r16
```

## 5. Convert and evaluate (Mac)

```bash
L=/Users/tedjoel/Projects/AI_Powered_Assistance/llama.cpp-src
# adapter -> GGUF (a temporary venv with torch + gguf + transformers; HF_HOME with the model)
python $L/convert_lora_to_gguf.py runs/r16/adapter --base-model-id LiquidAI/LFM3-VL-2B \
    --outfile runs/r16/lfm3-campus-lora.gguf --outtype f16
# serve the real Q4 GGUF the way the vest runs it, with the adapter
llama-server -m <models>/lfm3-vl-2b/LFM3-VL-2B-Q4_K_M.gguf --mmproj <models>/lfm3-vl-2b/mmproj-LFM3-VL-2B-F16.gguf \
    --lora runs/r16/lfm3-campus-lora.gguf --reasoning off --repeat-penalty 1.1 --swa-full \
    -c 4096 -ngl 99 -np 1 --cache-ram 0 --port 8090 --host 127.0.0.1
$PY eval_gguf.py --name r16                          # every test.jsonl question -> data/eval/r16.jsonl
$PY eval_gguf.py --name probe_r16 --labels probe_test.jsonl   # quicker: 120 questions
$PY eval_gguf.py --pair base r16                     # blind A/B file + separate .key.jsonl
# two judge agents score each half (LABELING_README Part 4; they never see the key or data/eval/)
$PY eval_gguf.py --tally base r16
```

- When comparing two similar models, send the judges only the questions where the answers
  differ. Count identical answers as ties with their earlier scores (RESULTS 6b).
- Also count, without a judge: "clear/safe" answers, `check_labels` rule breaks, "can't
  tell" and words per answer.

## 6. Put it on the vest (merged model)

Merging keeps the vest's speed and memory exactly as with the stock model. The merge tools
are built from `llama.cpp-src` (`llama-export-lora` isn't in Homebrew), and the F16 GGUF is
`LFM3-VL-2B-F16.gguf` from HF `LiquidAI/LFM3-VL-2B-GGUF`.

```bash
llama-export-lora -m LFM3-VL-2B-F16.gguf --lora runs/r16/lfm3-campus-lora.gguf -o merged-F16.gguf
llama-quantize merged-F16.gguf LFM3-VL-2B-campus-r16-Q4_K_M.gguf Q4_K_M
# board: ~/models-campus/lfm3-vl-2b/ = the merged file + a link to the stock mmproj
sudo cp V0.3/scripts/board-systemd/apa-local-llm.service.d/campus.conf \
    /etc/systemd/system/apa-local-llm.service.d/      # MODEL_DIR=/home/aditano/models-campus
sudo systemctl daemon-reload
```

- **Restart order** (after large copies the page cache starves the 372 MB image-encoder
  buffer, and the server segfaults):
  1. Stop `apa-v03` and `apa-local-assistant`.
  2. `sync; echo 3 | sudo tee /proc/sys/vm/drop_caches`.
  3. Start `apa-local-llm`, then the other two. A cold boot also works.
- **Speed check:**
  - On the Mac: `latency_probe.py --build probe_requests.json`.
  - On the board: `python3 latency_probe.py --run probe_requests.json --name r16`.
  - Compare the first-sentence median and p90 against base.
- **Undo:** delete `campus.conf`, `daemon-reload`, restart `apa-local-llm`.
- **Alternative:** `LORA=/path/adapter.gguf` in the service environment loads the adapter at
  run time (`local_assistant/scripts/start_llm_server.sh`). It is slower for big ranks; we
  didn't use it in the end.

## Files

| File | Does |
|---|---|
| `RESULTS.md`, `NEXT_STEPS.md`, `STYLE.md` | What we found; status and to-dos; the answer style (copy of `data/labels/STYLE.md`) |
| `common.py` | Paths, the vest's 640 px view, the board's exact prompt (`chat_example`, `openai_messages`) |
| `select_frames.py` | Start-up skip, blur filter, near-duplicate removal, thin to target, train/test split by time block |
| `add_extra_photos.py` | Adds a non-campus test set's photos (we used `general_3`) as training-only views |
| `LABELING_README.md`, `questions.txt` | Instructions and question bank for the labelling sessions |
| `check_labels.py` | Rule checker for answers (no numbers, no "clear/safe", ≤2 sentences, …) |
| `make_pick_page.py` | Style-round pick pages (`--round N`) |
| `photo_grid.py` | 2×2 photo sheets with ids, for labelling and judge agents |
| `make_check_page.py` | Ted's fact-check pages (filter by kind or regex, split into pages) |
| `to_training_jsonl.py` | Labels → prompt/completion rows in the vest's message layout |
| `setup_windows.ps1`, `WINDOWS.txt`, `LAB_PC_README.md` | Windows lab PC: setup, steps for a person, steps for Claude there |
| `check_model.py` | Load test after setup: one answer, and the model's layer kinds |
| `setup_server.sh` | Linux GPU server: uv venv, torch for its CUDA, transformers/peft, model download + load test |
| `train_lora.py` | LoRA on the language model only (vision frozen), loss on the answer only, early stopping |
| `export_gguf.sh` | Adapter → GGUF on a Linux server (`MERGE=1`: a full merged Q4_K_M) |
| `eval_gguf.py` | Ask a llama-server every test question; blind A/B pairs; tally verdicts |
| `latency_probe.py` | Time to first sentence on the board, base vs tuned |
| `tests/` | `python -m pytest tests` |
