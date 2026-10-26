# Offline voice assistant (V0.3 push-to-talk, local LLM)

Push-to-talk for the vest that runs **entirely on the device**: no internet, no API keys.

```
button ──► mic ──► speech-to-text ──► command? ──yes──► volume / battery / time / power / memory
           (Whisper, CPU)                │
                                         no
                                         ▼
                        camera frame + profile + recent turns ──► local LLM ──► speaker
                        (aspect-correct, 640 px)                  (llama.cpp)    (espeak / say)
```

Why it exists and what's in or out of scope: see [TASK.md](TASK.md).
Implementation assisted by Claude (Anthropic); reviewed and owned by the team.

## What it does

| Feature | How | Works without the LLM? |
|---|---|---|
| Answers questions about the scene | Local vision-language model through `llama-server` | n/a |
| Voice control | "volume up", "set volume to 50", "mute", "battery", "what time is it", "shut down" (asks for yes) | **yes**, rule-based and instant |
| Onboarding | First start asks name, occupation, usual places and preferences, which go into every prompt | yes |
| Memory | "remember that my office is room 210", "forget the office", "what do you know about me", "forget everything" (asks for yes) | yes |
| Follow-ups | Last 3 Q&A turns kept, trimmed to fit a 4K context window | n/a |
| Fail-safe | If the LLM is down: "I can't answer questions right now, but obstacle warnings are still on." | yes |
| Interrupt | Pressing the button again, or saying "stop", cuts off speech | yes |
| Camera | Native aspect ratio, area-averaged downscale (fixes the stretched demo image) | n/a |
| Fast answers | The picture is taken when the button is **pressed** and the model starts reading it while the user is still talking; at release only the question is left | n/a |
| Answer checking | Every image the model saw is saved in `data/frames/` and named in `data/latency_log.csv` next to the answer | n/a |

The profile, logs and saved frames live in `data/` on the device (git-ignored). Nothing is
uploaded. Turn frame saving off with `debug.save_frames: false`.

### Measuring speed

```bash
python -m apa_local bench --image hall.jpg --runs 5 --label qwen25vl            # new frame each run
python -m apa_local bench --image hall.jpg --runs 5 --prewarm --speak-s 2      # as `run` behaves
python -m apa_local bench --image hall.jpg --runs 5 --width 448                # smaller image
```

In `data/latency_log.csv`, `release_to_first_word_s` is the wait the user feels: letting go
of the button until the first word.

To compare machines on identical inputs, copy one machine's `data/` folder to another and
re-ask every logged question on its saved frame:

```bash
python -m apa_local replay --log ~/mac_data/latency_log.csv --label jetson-25w   # -> data/replay.csv
```

## Quick start on a Mac (about 15 minutes)

```bash
cd local_assistant
python3 -m venv .venv && source .venv/bin/activate
brew install portaudio llama.cpp
pip install -r requirements.txt
./scripts/download_models.sh          # speech-to-text model, ~150 MB
./scripts/start_llm_server.sh         # terminal 2; first run downloads the LLM (~3 GB)

python -m apa_local check             # shows what works
python -m apa_local text              # type questions, uses the webcam
python -m apa_local run               # Enter to talk, Enter to stop
```

`text` mode is the quickest way to try prompts and memory. `--fake-hw` simulates
volume and battery, `--image some.jpg` uses a fixed image, and `--speak` reads replies aloud.

## On the Jetson

1. **llama.cpp with CUDA**: build steps are at the top of `scripts/start_llm_server.sh`
   (about 45 minutes on the Orin Nano Super). Download the two model files into `~/models`
   with the `curl` lines there; the script then uses them automatically, fully offline.
2. **Python deps**: `pip install numpy PyYAML sherpa-onnx sounddevice` and
   `sudo apt install libportaudio2`. Use JetPack's OpenCV (don't pip-install opencv-python,
   it replaces the GStreamer-enabled build). `Jetson.GPIO` ships with JetPack.
3. **Camera**: V0.2 owns the CSI camera, so share its frames instead of opening it twice.
   Add the 3 lines shown in `apa_local/frame_share.py` to `V0.2/src/main.py`, then set
   `camera.source: "file:/dev/shm/apa_latest.jpg"` in `config.yaml`.
4. **Button**: set `trigger.kind: gpio` and `trigger.gpio_pin` (BOARD numbering). The default
   is a button from pin 15 to GND, active low. Jetson.GPIO may not enable the internal pull-up,
   so add a 10 kΩ resistor from the pin to 3.3 V.
5. **Speaker**: `sudo apt install espeak-ng`. If volume commands fail, run
   `amixer scontrols` and set `hardware.alsa_control` to the name it lists.
6. **Measure**: with V0.2 running at the same time,
   `python -m apa_local bench --image frame.jpg --label qwen25vl`, then record the
   numbers in [RESULTS.md](RESULTS.md).

## Memory budget (8 GB shared CPU + GPU)

Rough estimates to check with `bench` and `tegrastats`; these are not measurements:

| Piece | Approx. |
|---|---|
| JetPack desktop + system | 1.5-2 GB |
| V0.2 detection (YOLO-World) + Depth Anything small | 1-1.5 GB |
| Whisper base.en (CPU, int8) | ~0.3 GB |
| LLM, 4-bit, with vision and a 4K context | 2-3.5 GB, depending on the model |

If they don't fit together: try the smaller LLM (`SmolVLM2-2.2B`), drop the desktop
(boot to console), run depth less often, or lower `context_tokens` to 2048.

## Layout

```
apa_local/
  assistant.py    decision logic: confirmations, onboarding, commands, LLM
  commands.py     voice-command grammar (regex, no LLM)
  profile.py      profile, memory notes, onboarding interview
  prompt.py       system prompt and token budget
  llm.py          llama-server client (streams sentences, reads timings)
  stt.py          offline Whisper via sherpa-onnx
  tts.py          interruptible speech queue (say / espeak-ng)
  audio.py        mic recorder, keyboard or GPIO push-to-talk
  camera.py       webcam, GStreamer or shared-frame source; aspect-correct downscale
  frame_share.py  helper for V0.2 to share its frames
  hardware.py     volume, battery (shared/battery_monitor.py), power
  __main__.py     CLI: check, text, run, transcribe, bench
tests/            pytest, no hardware or model needed
```

## Status

Verified (in a Linux cloud machine, Oct 25 2026):
- `pytest`: 97 tests pass (commands, onboarding, memory, prompt budget, fail-safe,
  confirmations, streaming client against a simulated llama-server, camera aspect ratio,
  frame sharing).
- Offline speech-to-text on real meeting audio, 2 CPU cores: tiny.en runs about 7-8x real
  time but mishears ("915-945 because she's taught chapter"); base.en runs about 4x real time
  and gets it right ("9:15 to 9:45"). base.en is the default.
- First real run on Ted's Mac with gemma-3-4b (Oct 25): speech-to-text 0.2 s, first sentence
  6.5-7.2 s, about 29 tokens/s. Writing the reply takes about 0.5 s, so the time goes into
  reading the prompt and image. Measure with `bench --compare-image`.
- End-to-end `text` mode against a simulated llama-server: onboarding, question, remember,
  "what do you know about me", battery, volume, shutdown confirmation.

- Jetson Orin Nano Super (Ted's board, Oct 25): llama.cpp built with CUDA, all 140 tests
  pass, Qwen2.5-VL answers start ~0.6 s after release with the image read during speech;
  ~5 GB RAM used, ~15 W while answering. See RESULTS.md.

Not yet verified:
- On the Jetson: mic, speaker, GPIO button, `amixer`, the CSI camera.
- Running alongside V0.2 within 8 GB.

## Next steps

1. On a Mac: benchmark Qwen2.5-VL-3B (the default since Oct 25; see RESULTS.md) on
   forward-facing photos of hallways, doors and stairs, and tune `SYSTEM_PROMPT` in
   `prompt.py` on real questions.
2. On the Jetson: build llama.cpp, run `bench` with V0.2 running, and fill in RESULTS.md.
3. Wire the button and mic; add the 3 frame-sharing lines to V0.2.
4. Ideas for originality (Dr. Wang's main ask): remember where things are ("the door was on
   your left when you came in"), per-place notes, a daily-routine summary.
