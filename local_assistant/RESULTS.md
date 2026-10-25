# Results (fill in from the Jetson)

Numbers for the report. Fill these in from `python -m apa_local bench` (rows are also
appended to `data/bench.csv`) and from `data/latency_log.csv` after real `run` sessions.
Use a frame from the vest camera as `--image`.

## Mac baseline (Ted's Mac, Oct 25 2026, gemma-3-4b-it Q4_K_M + vision, 4K context)

3 spoken questions with the webcam image: speech-to-text 0.16-0.24 s, first sentence
6.5-7.2 s, total 6.9-7.6 s, about 29 tokens/s. Generation is about 0.5 s of that; the rest is
prompt and image processing.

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
