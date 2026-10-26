# Results (fill in from the Jetson)

Numbers for the report. Fill these in from `python -m apa_local bench` (rows are also
appended to `data/bench.csv`) and from `data/latency_log.csv` after real `run` sessions.
Use a frame from the vest camera as `--image`.

## Mac baseline (Ted's Mac, Oct 25 2026, gemma-3-4b-it Q4_K_M + vision, 4K context)

3 spoken questions with the webcam image: speech-to-text 0.16-0.24 s, first sentence
6.5-7.2 s, total 6.9-7.6 s, about 29 tokens/s. Generation is about 0.5 s of that; the rest is
prompt and image processing.

`bench --compare-image`, 5 questions, webcam photo of Ted's room:

| Mode | First sentence | Reading prompt | Prompt tokens | Writing |
|---|---|---|---|---|
| With image | 6.4-7.4 s (median 6.6) | ~6.0 s | ~445 | ~31 tok/s |
| Text only | 1.0-1.4 s (median 1.1) | ~0.7 s | ~200 | ~31 tok/s |

Image encoding costs about 5.4 s per question. Next: compare models with lighter vision
encoders (SmolVLM2, Qwen2.5-VL at 640 px).

Quality notes from this run: with no image, the old prompt let the model invent a scene
("a sidewalk ahead, a parked car about ten steps to your right"). Text-only now uses a
separate prompt that forbids describing surroundings. With the image it garbled the jersey
text ("DELUREI 23" for DELOREY 23); the prompt now says to read only clear text.

## Model comparison on the Mac (Oct 25 2026, 4-bit, vision, 4K context)

Only runs where the image was actually processed are counted; some runs reused a cached
image (10-17 prompt tokens), which bench now prevents. The test photo was taken by the
laptop webcam facing Ted, so "in front of me" and left/right don't match the vest's view.

| Model | First sentence | Image/prompt reading | Writing | Answer quality |
|---|---|---|---|---|
| gemma-3-4b-it | ~6.6 s | ~6.0 s | ~31 tok/s | Read the jersey as "DELUREI 23" (actual: DELOREY 23); **invented a door** 5 ft to the left and called the cream wall blue |
| SmolVLM2-2.2B | ~2.6 s | ~2.4 s | ~65 tok/s | One-word answers; ignores the system prompt; saw the #23 jersey; **invented a door** on the left |
| **Qwen2.5-VL-3B** | **~2.6 s** | **~2.3 s** | ~40 tok/s | Plaid shirt, couch, #23 jersey, posters all correct; read race bib **"10329" exactly**; "no door visible" correct; only doubtful detail: "a flag" |

Checked against the actual test photo (webcam facing Ted on a couch; jersey "DELOREY 23",
race bibs 1537 and 10329, photos and posters on the wall, no door in view).

**Chosen default: Qwen2.5-VL-3B**: as fast as SmolVLM2, about 2.5x faster than Gemma, and the
only model that didn't invent a door. Still to do: forward-facing test photos (hallway, door,
stairs) and Jetson numbers.

## Reading the image while the user talks (Mac, Qwen2.5-VL-3B, Oct 25 2026)

The picture is taken when the button is pressed and sent to the model right away; at
release only the question is new (12-13 prompt tokens instead of ~500).

| | Button release -> first word |
|---|---|
| Before (image read after release) | 3.1-5.1 s |
| After, 5 spoken questions | 0.51, 0.75, 0.79, 1.02, 1.96 s (median 0.79 s) |

Smaller image (`--width 448`): image reading 1.8 s instead of ~2.4 s, but it could no longer
read signs and called a couch a bed. With the image read during speech this saving no
longer matters, so 640 px stays.

Answers checked against the saved frames (`data/frames/`):

| Question | Answer | Check |
|---|---|---|
| What do you see? (camera on Ted) | "Ted is sitting on a bed... a jersey with the number 23" | Mostly right; third person (fixed: prompt says speak as "you") |
| Describe the room | bed with white comforter, dresser, closet with clothes, "Clear eyes, full hearts, can't lose", "Ted's Hoot Beer", lamp on the right | Right; poster text exact, "Hoot" for "Root"; 3 sentences got past the cap (fixed) |
| How do I get out? | door on the right side | Right |
| How far is that door? | about 10 feet | Plausible |
| How far is the door now? (camera ~3 ft from the door) | "now approximately 10 feet" | Wrong: repeated its earlier answer. Fixed by giving the model earlier questions only, not its earlier answers |

## Memory on the Mac (Qwen2.5-VL-3B, after a question, Oct 25 2026)

| Process | `top` MEM |
|---|---|
| llama-server | 1.1 GB (excludes the 1.8 GB 4-bit weights, which are memory-mapped from disk) |
| assistant (Python + Whisper base.en) | 0.4 GB |
| Total | about 3.3 GB |

Model files: `Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf` 1.8 GB, `mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf`
0.8 GB (the image encoder, counted inside llama-server's 1.1 GB). Jetson budget after
the system and V0.2 is roughly 4.5-5.5 GB, so it should fit; CUDA adds some overhead per
process. Measure with `tegrastats` on the Jetson.

## Jetson Orin Nano Super (8 GB), Oct 25 2026

Ted's board: JetPack 6.2 (L4T R36.4.3), 25W power mode, llama.cpp built from source with
CUDA (sm_87), Qwen2.5-VL-3B Q4_K_M + Q8_0 image encoder, 4K context, all layers on the GPU.
V0.2 was **not** running. `bench --image frame.jpg --runs 5 --compare-image --prewarm`:

| Mode | First sentence (median / worst) | Prompt reading | Writing |
|---|---|---|---|
| New image each question | 1.88 s / 3.68 s (first run) | 1.40 s (~575 tokens) | ~21 tok/s |
| Image read while the user talks (`run` default) | **0.61 s / 0.81 s** | 0.10 s (11-17 tokens) | ~19-21 tok/s |
| No image | 0.93 s / 1.08 s | 0.22 s | ~21 tok/s |

Compared with the M2 Mac: image reading is faster on the Jetson (1.40 s vs ~2.1-2.5 s;
the Orin's tensor cores), writing is slower (~21 vs ~38 tok/s; similar memory bandwidth, but
lower clocks). With the image read during speech, answers start in about 0.6 s on both.

`tegrastats` during the run:

| | |
|---|---|
| GPU load while answering | 90-99% (confirms GPU) |
| Board power (VDD_IN) | ~14-16 W answering, ~3.1 W idle; well under the 25 W mode |
| Temperatures | 43-49 C |
| RAM used, whole system with the server loaded | ~5.0-5.1 GB of 7.6 GB (no desktop session), so ~2.5 GB left for V0.2 |

RAM is higher than the Mac estimate (3.3 GB): on CUDA the weights are loaded into memory
rather than memory-mapped, plus the CUDA runtime. Next: run with V0.2 at the same time.

Answers on the Jetson: read "jersey 23, a sign 1537, a poster 10329" correctly (two race bibs);
no-camera replies said the camera isn't available, except once: "The path ahead is clear."
(fixed: the no-camera prompt now forbids calling anything clear or safe). "Can you read any
signs?" got "No, I can't read signs" despite readable bibs, so the "only read clear text"
rule may be too strict; watch this.

### Mac frames replayed on the Jetson (`replay`, Oct 25 2026)

The 9 questions asked on the Mac, re-asked on the Jetson with the same saved frames (each
question on its own, new image each time, no prewarm): first sentence median 2.07 s,
worst 3.32 s; image reading 1.39-1.40 s; ~21 tok/s; 14-16 W; ~5.0-5.1 GB RAM.

Answers broadly matched the Mac's (same model; wording differs run to run). Room
descriptions and "door on your right" were right on both. The Jetson called the #23
jersey "a poster of a basketball player" (the Mac read the 23), and once said to get out
"by stepping onto the bed". Distance was wrong on both: "about 3 steps" both from across
the room and with the door about one step away. So distances should come from the depth
model, not the LLM.

## End to end (button release -> first word spoken)

| Step | Median | Worst |
|---|---|---|
| Speech-to-text (base.en) | | |
| LLM first sentence | | |
| Voice command (no LLM) | | |
| Total | | |

## Speech-to-text

| Model | Machine | Speed | Notes |
|---|---|---|---|
| whisper tiny.en int8 | cloud Linux, 2 cores | ~7-8x real time | mishears names and numbers |
| whisper base.en int8 | cloud Linux, 2 cores | ~4x real time | clearly more accurate; default |
| whisper base.en int8 | Jetson CPU | | |
