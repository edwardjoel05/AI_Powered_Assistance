# Results (fill in from the Jetson)

Numbers for the report. Fill these in from `python -m apa_local bench` (rows are also
appended to `data/bench.csv`) and from `data/latency_log.csv` after real `run` sessions.
Use a frame from the vest camera as `--image`.

## LLM on the Jetson Orin Nano Super (8 GB), V0.2 running at the same time

| Model (4-bit) | Vision | Context | First sentence (median / worst) | Tokens/s | Free RAM during run | Answer quality (1-5) | Notes |
|---|---|---|---|---|---|---|---|
| gemma-3-4b-it | yes | 4096 | | | | | |
| Qwen2.5-VL-3B | yes | 4096 | | | | | |
| SmolVLM2-2.2B | yes | 4096 | | | | | |

## End to end (button release -> first word spoken)

| Step | Median | Worst |
|---|---|---|
| Speech-to-text (tiny.en) | | |
| LLM first sentence | | |
| Voice command (no LLM) | | |
| Total | | |

## Speech-to-text

| Model | Machine | Speed | Notes |
|---|---|---|---|
| whisper tiny.en int8 | cloud Linux, 2 cores | ~8x real time | 40 s meeting clip, accurate |
| whisper tiny.en int8 | Jetson CPU | | |
