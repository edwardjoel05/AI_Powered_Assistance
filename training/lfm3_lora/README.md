# LFM3-VL LoRA on campus photos

This folder teaches the vest's answer model (LFM3-VL-2B) to answer the way we want, using
campus photos from the vest camera and answers written by Claude. Ted picks the answer
style; the training is LoRA, and the result is a small adapter file that llama.cpp loads
next to the unchanged model (`--lora`). Undo = drop the flag.

Photos, labels and runs live in `data/` and `runs/`. Both are gitignored, because the
photos contain bystanders: keep them on this Mac and the Villanova server only.

## 1. Capture (vest board)

On the board (from the Mac: `ssh -o HostKeyAlias=jetson-second aditano@192.168.55.1`):

```bash
cd ~/AI_Powered_Assistance/V0.3
scripts/campus_mode.sh arm       # capture from the next power-on (what we did Nov 23)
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
parking, bike racks), indoors and out, at different times of day. Walk normally with the
camera at chest height, and stop for a few seconds at interesting spots. Variety of
places matters more than the number of photos.

## 2. Pick photos (Mac)

```bash
PY=/Users/tedjoel/Projects/AI_Powered_Assistance/local_assistant/.venv/bin/python
cd /Users/tedjoel/Projects/AI_Powered_Assistance-lfm3-lora/training/lfm3_lora
rsync -a -e 'ssh -o HostKeyAlias=jetson-second' aditano@192.168.55.1:campus-photos/ data/raw/
$PY select_frames.py data/raw/session*          # ~600 photos: ~500 train, ~100 test
```

- The view is the full sensor (`full`, 640×481), matching the vest since Nov 23
  (`V0.3/config.yaml` camera 1640×1232). If the vest goes back to the 1280×720 crop,
  use `--view mode4`, **before labelling**: answers must only mention what's in the
  view the model will see.
- `--add` adds a later day's sessions without touching photos that are already labelled.

## 3. Labels (a separate Claude session)

Point it at [`LABELING_README.md`](LABELING_README.md). Part 1 is the style round:
30 photos × 3 candidate answers → `data/labels/pick.html` → Ted picks → `STYLE.md`.
Part 2 labels everything, in resumable batches. Before training, `$PY check_labels.py`
must print OK.

## 4. Train (GPU server, campus network or VPN)

```bash
$PY to_training_jsonl.py --show 1                     # data/sft/{train,val,test}.jsonl
scp -r ../lfm3_lora ecegpu01.villanova.edu:apa-lora-kit       # code (data/ too, first time)
ssh ecegpu01.villanova.edu 'bash apa-lora-kit/setup_server.sh'  # once: venv, model, load test
ssh ecegpu01.villanova.edu
  source ~/apa-lora/venv/bin/activate; export HF_HOME=~/apa-lora/hf; cd apa-lora-kit
  python train_lora.py --data data --out runs/r16 --max-steps 20   # smoke test first
  python train_lora.py --data data --out runs/r16                  # ~2,000 examples, 2 epochs
  bash export_gguf.sh runs/r16/adapter                              # -> runs/r16/lfm3-campus-lora.gguf
```

`train_lora.py` prints what the loss is computed on. It must be exactly the answer text.

## 5. Does it help?

```bash
# Mac or Jetson: the real Q4 GGUF, the way the vest runs it
MODEL=lfm3-vl-2b PORT=8090 ../../local_assistant/scripts/start_llm_server.sh   # base
$PY eval_gguf.py --name base
# restart the server with  --lora runs/r16/lfm3-campus-lora.gguf  added, then
$PY eval_gguf.py --name lora
$PY eval_gguf.py --pair base lora      # blind A/B file; judged per LABELING_README Part 4
$PY eval_gguf.py --tally base lora
```

Also re-run the project test sets (`python -m apa_local test general_3`, and `heldout_nov9`
once) with and without the adapter. Check that there are no new "clear/safe" answers, and
that first-answer latency on the Jetson is unchanged.

## Files

| File | Does |
|---|---|
| `common.py` | Paths, the vest's camera crop + 640 px view, the board's exact prompt (`build_messages`) |
| `select_frames.py` | Blur filter, near-duplicate removal, thin to target, train/test split by time block |
| `LABELING_README.md`, `questions.txt` | Instructions and question bank for the labelling session |
| `check_labels.py` | Rule checker for answers (no numbers, no "clear/safe", ≤2 sentences, …) |
| `make_pick_page.py` | `pick.html` for the style round |
| `to_training_jsonl.py` | Labels → prompt/completion rows in the vest's message layout |
| `setup_server.sh` | GPU server: uv venv, torch for its CUDA, transformers/peft, model download + load test |
| `train_lora.py` | LoRA on the language model only (vision frozen), loss on the answer only |
| `export_gguf.sh` | Adapter → GGUF for `--lora` (or `MERGE=1`: a full merged Q4_K_M) |
| `eval_gguf.py` | Ask a llama-server every test question; blind A/B pairs; tally verdicts |
| `tests/` | `python -m pytest tests` |
