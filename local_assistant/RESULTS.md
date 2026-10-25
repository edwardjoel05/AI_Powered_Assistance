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

## LLM on the Jetson Orin Nano Super (8 GB), V0.2 running at the same time

| Model (4-bit) | Vision | Context | First sentence (median / worst) | Tokens/s | Free RAM during run | Answer quality (1-5) | Notes |
|---|---|---|---|---|---|---|---|
| gemma-3-4b-it | yes | 4096 | | | | | |
| Qwen2.5-VL-3B | yes | 4096 | | | | | |
| SmolVLM2-2.2B | yes | 4096 | | | | | |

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
