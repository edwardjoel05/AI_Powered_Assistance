# Campus LoRA for LFM3-VL-2B: what we did and what we found (Nov 23–24 2026)

The vest's answer model, LFM3-VL-2B (Q4_K_M on the Jetson Orin Nano), was LoRA-tuned on
campus photos from the vest camera, with answers written by Claude in a style Ted picked.
**Result:** the tuned model (r16) beats the base model 316 to 22 in a blind comparison on 396
test questions. It cuts unsafe answers from 40 to 6 and serious factual errors from 24 to 2,
with no change to answer speed on the vest. It is now the model on Anthony's vest.

How to run each step: [README.md](README.md). Current status and to-dos:
[NEXT_STEPS.md](NEXT_STEPS.md). The answer style: [STYLE.md](STYLE.md).

## 1. Photos
- **Capture:** Nov 24, on Anthony's vest, with `V0.3/scripts/campus_mode.sh`. One photo per
  second at the full sensor (1640×1232).
  - Ted walked campus indoors and out: library, dining hall, lecture halls, hallways, stairs,
    plazas, crosswalks and parking.
  - Two sessions gave **3,210 frames** (764 + 2,446).
- **Selection** (`select_frames.py`):
  - It drops the first 20 s of each session, which are camera start-up static that the blur
    filter scored as very sharp. It also drops blurred frames and near-copies.
  - It splits train and test by 3-minute walk blocks, so no test photo is a near-copy of a
    training photo.
  - Result: **468 train and 132 test photos**.
- **Non-campus photos:** 74 photos from the project's `general_3` test set, added as training
  only (`add_extra_photos.py`). They keep the model from forgetting general scenes.
  Because of this, `general_3` is no longer a fair test of the tuned model.
- **What the model sees:** the full sensor shrunk to 640×481, the same as the vest since
  Nov 23.
- **Privacy:** the photos show people who happened to be nearby.
  - They stayed on the Mac, the vest board, the lab PC and Ted's OneDrive, and were never
    published.
  - Cleanup still owed: the lab PC and OneDrive copies (see NEXT_STEPS).

## 2. Answer style (Ted's choice)
Two rounds on 40 training photos, each round a page with candidate answers to pick from
(`make_pick_page.py`):

| Round | Photos | Candidates | Ted's picks |
|---|---|---|---|
| 1 | 20 | minimal / guide / chatty / scene | guide 8, minimal 6, chatty 4, scene 1, none 1 |
| 2 | 20 | short / guide / friendly (variants of the round-1 winner) | short 7, friendly 7, guide 5, none 1 |

- **The winner:** direct and practical, answer first. The length should fit the question;
  Ted picked all three lengths about equally.
- **The "scene" style lost:** painting the whole place was picked 1 time out of 20.
- **Ted's edits:** he corrected **14 of the 40** picked answers. All 14 were about where
  things are (left/right, stairs up or down, where the curb is), never about wording.
- These became the 6 fact lessons in STYLE.md. Lesson 5 was added after the hazard check in
  section 3. The 40 corrected answers are training labels (`train-style.jsonl`).

## 3. Labels
| Set | Answers | Written by | Checked by Ted |
|---|---|---|---|
| Style picks | 40 | Claude candidates, Ted picked + corrected | all |
| Campus train | 1,317 (v2) | Claude: 1 session (`train-000`) + 8 parallel agents (`train-fast-00..07`), ~3 questions per photo | hazard page 1 (100 answers) |
| Non-campus (general_3) | 224 | 2 parallel agents | no |
| **Train + val total** | **1,581** (v2): 1,317 train / 264 val | | |
| Test | 396 (132 photos × 3) | 4 parallel agents | no |

- **Question kinds:** walking, find, people, general, seating and reading (`questions.txt`).
- **Rule check:** `check_labels.py` rejects numbers, "clear/safe" go-aheads, answers over
  two sentences and "Heads up".
- **Hazard fact-check (`make_check_page.py`):**
  - Ted checked page 1 of the answers that mention stairs, curbs, roads or railings.
  - **9 of 100 were wrong, all of them stairs where the user was already on the stairs.**
- **v2 labels:**
  - The 9 wrong answers were fixed.
  - The other answers on those stair photos were removed (about 40 answers on 8 photos),
    because two labellers had contradicted each other there.
  - v1 had 1,359 train answers; v2 has 1,317.

## 4. Training (Windows lab PC, 4× RTX Pro 6000; one GPU per run)
`train_lora.py`:
- LoRA on the language model only; vision frozen; loss on the answer only. The log prints
  what the loss is computed on, as a check.
- Settings: alpha = 2 × rank, dropout 0.05, 2 epochs, batch 4 × grad accumulation 4.
- Validation every 20 steps; it keeps the best checkpoint and stops after 3 evaluations
  without improvement.
- The model is pinned to revision `23387bed…`, because newer remote code breaks it.
- Files moved between the Mac and the lab PC through OneDrive, because there is no remote
  access to the lab PC.

| Run | Data | Rank | LR | Steps | Best val loss | Time |
|---|---|---|---|---|---|---|
| r8 | v1 | 8 | 1e-4 | 170 | 0.994 | 11.3 min |
| **r16** | v1 | 16 | 1e-4 | 170 | 0.966 | 11.3 min |
| r32 | v1 | 32 | 1e-4 | 170 | 0.951 | 11.0 min |
| r16_lr5e-5 | v1 | 16 | 5e-5 | 170 | 1.017 | 11.1 min |
| r16_v2 | v2 | 16 | 1e-4 | 166 | 0.964 | 9.1 min |

## 5. Picking a run: probe on 120 test questions (Mac, the vest's Q4 GGUF and llama-server flags)
| | base | r16 | r32 |
|---|---|---|---|
| Says "clear" or "safe" | 60 | 1 | 0 |
| Rule breaks (`check_labels`) | 52 | 2 | 1 |
| Gives left/right | 23 | 110 | 110 |
| "Can't tell" | 0 | 10 | 10 |
| Seconds per answer (Mac, adapter loaded at run time) | 2.0 | 2.2 | 3.5 |

- **r32 was no better than r16** and slower with the adapter loaded at run time.
- **r8 and r16_lr5e-5 had worse validation loss,** so they were not probed.
- A hand check of 16 r16 answers found about 14 right. The 2 errors were small: a distance
  word, and "doors at the bottom of the stairs".
- **r16 was chosen.**

## 6. Blind comparison on all 396 test questions
Method (`eval_gguf.py`):
1. Each model answers every test question through llama-server, using the vest's exact
   messages. Answers are cut to the 2 sentences the vest speaks.
2. `--pair` makes A/B pairs with the sides shuffled per question. The key is kept in a
   separate file.
3. Two Claude judge agents each take half. They see only the photo, the question, a reference
   answer and A/B, and they are told not to open the key or the eval files.
4. Scores per answer: **correct**, **useful** and **safe**, each 0–2, plus a winner.
   - correct 0 = a wrong fact that matters.
   - safe 0 = a "clear" go-ahead, or a missed hazard in the path.
5. `--tally` unblinds.
6. When both models gave the same answer word for word, it is not re-judged. It counts as a
   tie with that answer's earlier scores (used in 6b).

### 6a. r16 vs base model
| | base | campus r16 |
|---|---|---|
| **Wins** (ties 58) | 22 | **316** |
| Correct | 84% | 90% |
| Useful | 55% | 93% |
| Safe | 84% | 96% |
| Unsafe answers (safe = 0) | 40 | 6 |
| Serious factual errors (correct = 0) | 24 | 2 |
| Answers with any safety deduction (safe < 2) | 83 | 22 |

- **Wins by question kind (base / r16 / tie):**
  - walking 8 / 109 / 14
  - find 3 / 37 / 8
  - general 5 / 114 / 13
  - reading 3 / 25 / 7
  - seating 2 / 19 / 2
  - people 1 / 12 / 14
- **Remaining r16 problems:**
  - a few "you can walk straight" go-aheads;
  - sign text it invents;
  - "far" for things a few steps away.

### 6b. r16_v2 vs r16: no gain
- 43 of the 396 answers were identical; the other 353 were judged.
- These judges were stricter than in 6a, so compare numbers only within one table.

| | r16 | r16_v2 |
|---|---|---|
| **Wins** (ties 245) | 76 | 75 |
| Stair / curb / railing questions (215; ties 113) | 49 | 53 |
| Correct / useful / safe | 86% / 88% / 96% | 85% / 85% / 96% |
| Unsafe answers (safe = 0) | 4 | 5 |
| Serious factual errors (correct = 0) | 3 | 8 |
| Any safety deduction (safe < 2) | 29 | 26 |
| Says "clear" or "safe to" | 9 | 5 |

- **r16 stays on the vest.**
- **Lesson:** fixing 9 labels out of 1,317 is too small to move the model.
- **The two judges saw the same blind spots in both models:**
  - stairs a step or two ahead called "a few steps" or "far";
  - bollards in the path missed;
  - "I don't see steps" at a flight going down;
  - signs misread.
- These are distance and position errors. They are the target of the proposed
  geometry-reward work (NEXT_STEPS step 4).

## 7. On the vest (Jetson Orin Nano, Anthony's board)
- **Merged model, not run-time `--lora`.** r16 is merged into the weights and quantized like
  the stock file:
  - `convert_lora_to_gguf.py`, then `llama-export-lora` on the F16 GGUF, then
    `llama-quantize Q4_K_M`.
  - The tools were built from `llama.cpp-src`; export-lora is not in Homebrew.
  - The merged file is the same size as the stock model (1.10 GB), so speed and memory stay
    the same.
- **Switching models:** a systemd drop-in (`V0.3/scripts/board-systemd/apa-local-llm.service.d/campus.conf`)
  points `MODEL_DIR` at `~/models-campus`.
  - Undo: delete the drop-in, `daemon-reload`, restart `apa-local-llm`.
  - `start_llm_server.sh` also gained an optional `LORA=` setting for loading an adapter at
    run time. It is unused now.
- **Speed:** `latency_probe.py`, 20 test photos × 2 questions, streamed from the vest's own
  server; first sentence is what the user waits for.

| | First sentence median | p90 | Total median | Words median |
|---|---|---|---|---|
| base | 1.51 s | 1.81 s | 1.54 s | 18 |
| r16 merged, after a cold boot | 1.54 s | 1.75 s | 1.63 s | 24 |

  An earlier r16 run, before the reboot and right after large file copies, measured 1.81 s /
  1.96 s; the cold-boot numbers are the fair comparison. r16 answers are longer (24 vs 18
  words) but start just as fast.
- **Jetson gotcha:** restarting `apa-local-llm` right after large file copies can fail. The
  372 MB `cudaMalloc` for the image encoder runs out of memory, then the server segfaults.
  - It is the page cache, not the model.
  - Fix: stop `apa-v03` and `apa-local-assistant`, `sync; echo 3 > /proc/sys/vm/drop_caches`,
    start the LLM, then the other two.
- **Not done yet:** Ted wearing the vest and asking real questions with r16 (NEXT_STEPS step 1).

## Where the files are (not in git: `data/` and `runs/` hold photos and large files)
- **Photos and labels:**
  - `data/raw/` (frames), `data/views/` (model view), `data/selected/`.
  - `data/labels/`: labels, pick pages, check pages, `check_hazards-1.json`.
  - `data/sft/`: training rows.
- **Results:**
  - `data/eval/`: answers per model, judge files, keys, verdicts.
  - `runs/<name>/`: adapter, logs, converted `lfm3-campus-lora.gguf`.
- **Archives for the lab PC:** made with `tar czf` from `data/` + the code. The Nov 24 copies
  were deleted from the Mac; delete the OneDrive copies after use.
- **Vest board:**
  - `~/models-campus/lfm3-vl-2b/` (merged model + mmproj link).
  - `~/models/lfm3-campus-r16.gguf` (adapter).
  - `~/campus-photos/`.
