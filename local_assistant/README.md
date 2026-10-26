# Offline voice assistant (push-to-talk, local AI)

## What this is

The vest's "ask a question" feature, running **entirely on the device**: no internet, no
cloud, no API keys. Hold the button, ask something like "Is there a door?", and it answers
out loud using a small AI model that looks at the camera and runs on the Jetson.

It's a separate piece from the obstacle warnings (V0.1/V0.2). Those keep running even if this
part is slow or crashes.

Results so far (details in [RESULTS.md](RESULTS.md)):
- **Answers start about 0.6 seconds** after you let go of the button, on the Jetson and on a Mac.
- **Model:** default is now **Qwen3.5-2B** (Alibaba, Feb 2026): smaller than the tested
  Qwen2.5-VL-3B and better on Qwen's published benchmarks, **but not yet tested on our photos**.
  Qwen2.5-VL-3B (tested, chosen over Gemma 3 4B and SmolVLM2 because it didn't make things up)
  is one command away: `MODEL=qwen2.5-vl-3b`.
- **Jetson cost:** about 15 W while answering, 3 W idle; about 5 GB of its 7.6 GB memory.
- **Weak spot:** it can't judge distances. Those should come from the depth model.

Why it exists and what's in or out of scope: [TASK.md](TASK.md).
Written with help from Claude (Anthropic); reviewed and owned by the team.

## What you can say to it

| Say | What happens | Needs the AI model? |
|---|---|---|
| Any question: "What's in front of me?", "Where's the door?", "Read the sign" | Takes a photo and the AI answers in 1-2 sentences | yes |
| "Volume up / down", "set volume to 50", "mute", "unmute" | Changes the volume | no, instant |
| "Battery", "What time is it?" | Tells you | no |
| "Repeat that", "Stop" | Repeats / stops talking (pressing the button also stops it) | no |
| "Remember that my office is room 210" | Saves a note the AI will use from then on | no |
| "Forget the office", "Forget everything" (asks yes/no) | Deletes notes / the whole profile | no |
| "What do you know about me?" | Reads back the profile and notes | no |
| "Set up my profile" | Asks your name (and confirms it), job, usual places, preferences | no |
| "Shut down", "Restart" (asks yes/no) | Powers off, only if enabled in `config.yaml` | no |
| "Help", "Status" | Lists commands / says whether everything is working | no |

If the AI model isn't running, it says so and adds that obstacle warnings are still on;
voice commands keep working. Your profile, logs and photos stay on the device in `data/`.

## Quick start on a Mac (about 15 minutes)

```bash
cd local_assistant
python3 -m venv .venv && source .venv/bin/activate
brew install portaudio llama.cpp
pip install -r requirements.txt
./scripts/download_models.sh          # speech-to-text model, ~150 MB
./scripts/download_llm.sh             # the AI model, ~2 GB (default qwen3.5-2b)
./scripts/start_llm_server.sh         # in a second terminal

python -m apa_local check             # shows what works
python -m apa_local run               # Enter, speak, Enter. Type q to quit.
```

Other ways to run it:

| Command | What it does |
|---|---|
| `python -m apa_local text` | Type questions instead of speaking (`--speak` to hear answers, `--image x.jpg` to use a photo) |
| `python -m apa_local bench --image x.jpg` | Speed test with a photo |
| `python -m apa_local replay --log other/latency_log.csv` | Re-ask questions on their saved photos (e.g. Mac photos on the Jetson) |
| `python -m apa_local report` | **Plain summary of all your results** |
| `python -m apa_local transcribe x.wav` | Test speech-to-text on a recording |

## On the Jetson

Tested on the Orin Nano Super (8 GB), JetPack 6.2, on Oct 25 2026.

1. **Build llama.cpp** (the program that runs the AI) with GPU support, about 45 minutes,
   once. The exact commands are at the top of `scripts/start_llm_server.sh`. Then download
   a model with `./scripts/download_llm.sh` (uses curl, since that build can't download).
2. **Copy the project** from a Mac if the Jetson can't log in to GitHub:
   `rsync -av --exclude '.venv' --exclude 'data' --exclude 'models' ~/AI_Powered_Assistance/ ted@192.168.55.1:~/AI_Powered_Assistance/`
3. **Python:** in `local_assistant/`, run
   `python3 -m venv --system-site-packages .venv && source .venv/bin/activate && pip install numpy PyYAML sherpa-onnx sounddevice pytest`,
   then `./scripts/download_models.sh` and `python -m pytest -q`. Use JetPack's OpenCV;
   don't pip-install opencv-python.
4. **Start:** `./scripts/start_llm_server.sh` in one terminal, `python -m apa_local run` in another.

Still to set up on the vest:
- **Camera:** V0.2 already uses the camera, so it has to share its frames. Add the 3 lines
  shown in `apa_local/frame_share.py` to `V0.2/src/main.py` and set
  `camera.source: "file:/dev/shm/apa_latest.jpg"` in `config.yaml`.
- **Button:** `trigger.kind: gpio`, `trigger.gpio_pin: 15` (button to GND, plus a 10 kΩ pull-up to 3.3 V).
- **Speaker volume:** if volume commands fail, run `amixer scontrols` and put the name it
  shows in `hardware.alsa_control`.

## Switching AI models

| Name | What it is | Download | Memory on disk |
|---|---|---|---|
| `qwen3.5-2b` (default) | Qwen3.5, Feb 2026, 2B | `./scripts/download_llm.sh` | 1.28 + 0.67 GB |
| `qwen2.5-vl-3b` | Qwen2.5-VL, Jan 2025, 3B. **Tested Oct 25** | `./scripts/download_llm.sh qwen2.5-vl-3b` | 1.8 + 0.8 GB |
| `qwen3-vl-2b` / `qwen3-vl-4b` | Qwen3-VL, Sep 2025 (official Qwen files) | `./scripts/download_llm.sh qwen3-vl-4b` | ~1.1 / ~2.5 GB + encoder |
| `qwen3.5-4b` | Qwen3.5 4B, best published scores that fit | `./scripts/download_llm.sh qwen3.5-4b` | ~3 GB + encoder; tight next to V0.2 |

Start a specific one with `MODEL=qwen3-vl-4b ./scripts/start_llm_server.sh`. Thinking mode
is turned off for Qwen3.5 (it would add seconds). Compare them fairly with
`bench --label <name>` and `replay --label <name>`, then `report`.

## Seeing your results

Everything is logged automatically to `data/` (not uploaded to GitHub). The easiest way
to read it:

```bash
python -m apa_local report        # prints a summary and saves data/summary.md
```

The files, if you want to open them in Excel or Numbers:

| File | One row per | Look at first |
|---|---|---|
| `data/latency_log.csv` | question you asked in `run` or `text` | `question`, `answer`, `wait_for_first_word_s`, `photo_file` |
| `data/frames/*.jpg` | photo the AI looked at | the file named in `photo_file`, to check the answer |
| `data/bench.csv` | speed-test question | `label`, `test_type`, `first_sentence_s`, `answer` |
| `data/replay.csv` | photo asked about again | `answer_before` vs `answer_now` |
| `data/profile.json` | your profile and notes | |
| `*.old-<date>.csv` | older files with the previous column names | still included in `report` |

### What each column means

<!-- generated from apa_local/report.py; keep them in sync -->
**`data/latency_log.csv`: every question asked in `run` or `text`**

| Column | Meaning |
|---|---|
| `time` | When the question was asked |
| `question` | What the speech-to-text heard (or what was typed) |
| `answer` | What the device said back |
| `handled_by` | llm = the AI model answered; command = a voice command like volume; onboarding = the setup questions; fallback = the AI was unavailable |
| `command` | Which voice command, if handled_by is command |
| `wait_for_first_word_s` | THE KEY NUMBER: seconds from letting go of the button to the first spoken word |
| `wait_for_full_answer_s` | Seconds from letting go of the button until the whole answer was ready |
| `question_length_s` | How long the user spoke |
| `speech_to_text_s` | Seconds to turn the recording into text |
| `image_reading_s` | Seconds the AI model spent reading its input after release (mostly the photo; near 0.1 when the photo was already read while the user was talking) |
| `tokens_read` | How many new tokens (word pieces) the model had to read; ~12 = photo already read, ~500 = photo read after release |
| `writing_speed_tok_per_s` | How fast the model wrote the answer, in tokens per second |
| `model_first_sentence_s` | Seconds from sending the question to the model until its first sentence |
| `model_total_s` | Seconds from sending the question to the model until it finished |
| `image_read_early` | True if the photo was fully read while the user was still talking |
| `image_sent` | True if a camera photo went with the question |
| `photo_file` | The exact photo the model saw, in data/frames/ |

**`data/bench.csv`: speed tests**

| Column | Meaning |
|---|---|
| `time` | When the test ran |
| `machine` | Computer name (e.g. Mac, ted-desktop = the Jetson) |
| `label` | Name given with --label, e.g. the model and power mode |
| `test_type` | new image = a fresh photo every question; no image = text only; image read early = photo sent first, like pressing the button and talking |
| `image_width_px` | Photo width sent to the model |
| `question` | Test question |
| `answer` | Model's answer |
| `first_sentence_s` | Seconds until the first sentence (the wait the user would feel, minus speech-to-text) |
| `full_answer_s` | Seconds until the answer finished |
| `image_reading_s` | Seconds spent reading the prompt and photo |
| `tokens_read` | Tokens (word pieces) the model read; a photo is several hundred |
| `tokens_written` | Tokens in the answer |
| `writing_speed_tok_per_s` | Writing speed in tokens per second |
| `memory_total_mb` | Total RAM (Linux/Jetson only) |
| `memory_free_mb` | RAM still available during the test (Linux/Jetson only) |

**`data/replay.csv`: the same photos asked again**

| Column | Meaning |
|---|---|
| `time` | When the replay ran |
| `machine` | Computer that answered this time |
| `label` | Name given with --label |
| `photo_file` | The saved photo used |
| `question` | The original question |
| `answer_before` | Answer when the question was first asked (e.g. on the Mac) |
| `answer_now` | Answer this time (e.g. on the Jetson) |
| `first_sentence_s` | Seconds until the first sentence this time |
| `full_answer_s` | Seconds until the answer finished |
| `image_reading_s` | Seconds spent reading the photo |
| `writing_speed_tok_per_s` | Writing speed in tokens per second |
## Glossary

| Term | Meaning |
|---|---|
| **Model** | The AI's learned "brain": a file of numbers. Default: Qwen3.5-2B (about 2 billion numbers, 1.28 GB at 4-bit) plus its image encoder (0.67 GB). Tested earlier: Qwen2.5-VL-3B (1.8 GB + 0.8 GB). |
| **llama.cpp / llama-server** | The free program that runs the model on the Mac or Jetson. `llama-server` runs it as a local service on port 8080 that the assistant talks to (nothing leaves the device). |
| **Token** | A word piece; the AI reads and writes in tokens. Roughly 3/4 of a word. A photo is several hundred tokens. |
| **Image reading** (`image_reading_s`) | Time the AI spends taking in the photo and question before it can answer. The slow part. |
| **Reading the photo early** | The photo is taken when you *press* the button and the AI reads it while you're still talking, so at release only your question is left. This is why answers start in ~0.6 s instead of ~2 s. |
| **Writing speed** (`tok/s`) | How fast it produces the answer, in tokens per second. Above ~5 tok/s is faster than speech. |
| **First word / first sentence** | Answers are spoken a sentence at a time, so the first sentence is what you wait for. |
| **Typical / worst** | Median (half the times were faster) and slowest. |
| **4-bit, Q4_K_M, Q8_0** | Compression levels for the model file. 4-bit makes the 3B model fit in 1.8 GB with little quality loss. |
| **GGUF** | The model file format llama.cpp uses. |
| **Speech-to-text (Whisper base.en)** | Turns your voice into text, on the CPU, in about 0.2 s. |
| **Context (4096 tokens)** | How much text plus photo the AI can consider at once. Kept small for speed and memory. |
| **tegrastats** | NVIDIA's tool for live Jetson memory, power and temperature (`tegrastats --interval 1000`). |
| **Power mode (25W, MAXN SUPER)** | The Jetson's power limit setting. We tested at 25W; it only drew ~15 W. |

## How it works

```
press button ─► photo taken ─► AI starts reading the photo
                                        │
speak ─► let go ─► speech-to-text ─► command? ─yes─► volume / battery / time / memory / power
                                        │no
                                        ▼
                     question (+ profile, earlier questions) ─► AI answers ─► speaker,
                                                                 (llama.cpp)   one sentence
                                                                               at a time
```

The photo goes to the AI as its own message and the question as the next one, so the photo
can be read before the question exists (see `prompt.py`; Qwen3.5 needs this layout to reuse
the pre-read photo). The AI gets the user's earlier *questions* but not its own earlier answers; with its answers
it repeated old claims (a door "10 feet away" while standing at it). Answers are capped at
two sentences. Without a camera it's told it can't see, and must never call anything clear
or safe.

Code (`apa_local/`):

| File | Job |
|---|---|
| `assistant.py` | Decides what to do with each question: confirmation, setup, command or AI |
| `commands.py` | Voice-command phrases (no AI) |
| `profile.py` | Profile, notes, setup interview |
| `prompt.py` | Instructions given to the AI and the size budget |
| `llm.py` | Talks to llama-server, speaks sentences as they arrive |
| `stt.py`, `tts.py`, `audio.py` | Speech-to-text, speech output, mic and button |
| `camera.py`, `frame_share.py` | Camera (without stretching) and frame sharing with V0.2 |
| `hardware.py` | Volume, battery, power |
| `report.py` | CSV columns, their meanings, and the `report` summary |
| `__main__.py` | The commands: `check`, `text`, `run`, `bench`, `replay`, `report`, `transcribe` |

`tests/`: 148 automated tests, no hardware needed; they pass on the Mac, Linux and the Jetson.

## Status

Done and measured:
- Works fully offline on a Mac (M2) and on the Jetson Orin Nano Super.
- Three models compared on the same photo, answers checked by hand; Qwen2.5-VL-3B chosen.
  Default since Oct 26: Qwen3.5-2B, on published benchmarks; needs our own bench/replay check.
- Answers start ~0.6 s after release on both machines; Jetson ~15 W, ~5 GB memory.
- Speech-to-text, voice commands, setup with name confirmation, memory notes, fail-safe.

Not done yet:
- Running at the same time as V0.2 on one Jetson (memory is the question: ~2.5 GB left).
- Distances: the AI guesses ("3 steps" both across the room and at the door). Plan: stop it
  giving numbers now; later pass V0.2's measured depth to it.
- On the vest: mic, speaker, button, the 3-line camera-sharing change in V0.2.
- Test Qwen3.5-2B (new default) and optionally Qwen3-VL 2B/4B and Qwen3.5-4B with `bench`
  and `replay` on the same photos; switch back with `MODEL=qwen2.5-vl-3b` if it's worse.
