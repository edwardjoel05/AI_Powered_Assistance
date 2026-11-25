# Offline voice assistant

The vest's "ask a question" feature, running **entirely on the device**: no internet, no
cloud, no API keys. Hold the button, ask "Is there a door?", and a small AI model looks at
the camera and answers out loud. It's separate from the obstacle warnings (V0.2), which keep
running even if this part is slow or crashes.

**Where it stands (Oct 31 2026):** model **LFM3-VL-2B** (Liquid AI) with an object detector,
running on the Jetson: first words about 1.4 s after a question (about 0.9 s when the photo
is read while you talk); 57 of 76 questions on photos it was never tuned on fully right (Qwen3.5-2B,
the previous model: 47). It also runs alongside V0.2's obstacle detection with 2 GB of memory to
spare, though answers then take about 2.3 s. Details: [docs/RESULTS.md](docs/RESULTS.md).

## What's in this folder

| Folder / file | What it is |
|---|---|
| `apa_local/` | The program |
| `config.yaml` | Settings (camera, button, model address, volume…) |
| `scripts/` | One-time setup and starting the AI model server |
| `test_sets/` | Photos with questions and the right answers, for grading the AI: `dev/` to tune on, `test/` held out, `detector/` for stairs/poles detectors ([README](test_sets/README.md)) |
| `docs/` | [RESULTS.md](docs/RESULTS.md) (what we measured), [REFERENCE.md](docs/REFERENCE.md) (models, Jetson setup, data columns, glossary), [TASK.md](docs/TASK.md) (scope and rules) |
| `tests/` | Automated checks of the code (`python -m pytest -q`) |
| `data/` | Made when you run it: logs, photos, results CSVs, your profile. Not in git. Older-format CSVs go to `data/old/` |
| `models/` | Downloaded speech-to-text model. Not in git |

## Everyday use (Mac)

Two Terminal tabs, both in `local_assistant/`:

```bash
# tab 1: the AI model server (leave running)
./scripts/start_llm_server.sh

# tab 2
source .venv/bin/activate
python -m apa_local run            # talk to it: Enter, speak, Enter. q to quit
python -m apa_local text           # type questions instead
python -m apa_local test general_1   # grade the AI on a dev set (test_sets/README.md lists them)
python -m apa_local report         # plain summary of all results
```

First time on a new machine: see [Setup](#setup).

## What you can say

| Say | What happens |
|---|---|
| Any question: "What's in front of me?", "Where's the door?", "Read the sign" | Takes a photo; the AI answers in 1-2 sentences |
| "Volume up / down", "set volume to 50", "mute", "unmute" | Changes the volume (instant, no AI) |
| "Battery", "What time is it?" | Tells you |
| "Repeat that", "Stop" | Repeats / stops talking (pressing the button also stops it) |
| "Remember that my office is room 210", "Forget the office", "Forget everything" | Notes the AI uses from then on |
| "What do you know about me?", "Set up my profile" | Reads back / redoes the profile (name, job, usual places) |
| "Shut down", "Restart" | Asks yes/no; only if enabled in `config.yaml` |
| "Help", "Status" | Lists commands / says whether everything works |

If the AI isn't running, it says so and that obstacle warnings are still on; voice commands
keep working.

## Safety rules built in

Small models make confident mistakes, so some answers are fixed in code, not left to the AI:
"the path is clear" becomes "I don't see anything in the way"; "it's safe to cross/walk"
becomes "I can't tell if it's safe from a photo, so check with your cane or ask someone";
guessed distances ("10 meters") become "some distance"; any question about crossing ends
with "listen for cars or use the crossing signal". Text questions get a sharper photo.

**Object detector:** a YOLO detector looks at the same photo and its findings go to the AI
("person ahead, very close, in your path"). If it sees someone or something right in front
of you, questions about the way ahead start with "There's a person right in front of you."
and no sentence may say the way is clear. On the Jetson this reads V0.2's detections instead
of running a second detector. On a Mac: `pip install -r requirements-detector.txt` once.

## Setup

```bash
cd local_assistant
python3 -m venv .venv && source .venv/bin/activate
brew install portaudio llama.cpp          # Mac
pip install -r requirements.txt
./scripts/download_models.sh              # speech-to-text, ~150 MB
./scripts/download_llm.sh                 # the AI model (LFM3-VL-2B), ~1.5 GB
python scripts/get_test_sets.py           # test photos (only needed for `test`)
python -m apa_local check                 # shows what works
```

Jetson setup, other models and every data column: [docs/REFERENCE.md](docs/REFERENCE.md).

Written with help from Claude (Anthropic); reviewed and owned by the team.
