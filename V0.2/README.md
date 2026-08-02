# V0.2 — TTS Navigation Cues

Spoken navigation cues from the live detection stream so the user does not need to look at the DisplayPort overlay.

Builds on **V0.1** (camera → YOLO → overlay). Adds a **cue policy** (priority + direction + cooldown) and a **non-blocking TTS worker**.

## What it does

1. Reuses V0.1 capture + YOLO detection (TensorRT `.engine` on Jetson, `.pt` fallback on Mac)
2. Picks the highest-priority navigation-relevant object in view
3. Maps bbox center to **left / center / right**
4. Speaks short phrases (e.g. `person on the left`, `chair ahead`, `bus ahead`)
5. Rate-limits speech with cooldown + change-of-scene
6. Overlay remains optional; **headless + audio** works

## Layout

```
V0.2/
  config.yaml
  requirements.txt
  scripts/setup_tts.sh
  src/
    main.py           # camera → detect → overlay? → cue → tts
    cue_policy.py     # priority, direction, cooldown, phrases
    tts_engine.py     # non-blocking worker (log | pyttsx3)
  tests/
    test_cue_policy.py
    test_tts_engine.py
```

V0.1 modules (`camera`, `detector`, `overlay`, `display`) are imported via `sys.path` — not copied.

## Setup

### Mac (dev)

```bash
cd V0.2
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -r ../V0.1/requirements-jetson.txt   # ultralytics + opencv for main.py
```

### Jetson (deploy)

```bash
# Prefer sharing V0.1 venv if already set up:
source ../V0.1/.venv/bin/activate
pip install pyttsx3 pyyaml

# Offline speech backend (espeak-ng):
sudo apt-get install -y espeak-ng espeak-ng-data

# Or use the helper script:
chmod +x scripts/setup_tts.sh
./scripts/setup_tts.sh
```

On Jetson, if system OpenCV is needed:

```bash
export PYTHONPATH=/usr/lib/python3.10/dist-packages:$PYTHONPATH
```

## Run

### Unit tests (no camera / no audio device)

```bash
cd V0.2
source .venv/bin/activate
pytest tests/ -q
```

### Mac headless smoke (log backend)

```bash
python src/main.py \
  --source ../V0.1/tests/fixtures/bus.jpg \
  --no-display \
  --tts-backend log \
  --max-frames 10
```

Expected lines like:

```
CUE: person ahead
# or
CUE: bus ahead
```

### Jetson live (C270 + optional display)

```bash
python src/main.py --source 0
# headless audio only:
python src/main.py --source 0 --no-display
```

## CLI flags

| Flag | Description |
|------|-------------|
| `--source 0` | USB camera index |
| `--source path/to/image.jpg` | Still image (repeats each frame) |
| `--source synthetic` | Built-in test pattern |
| `--no-display` | Headless (no OpenCV window) |
| `--no-tts` | Disable speech |
| `--tts-backend log` | Print `CUE: …` to stdout (CI / Mac) |
| `--tts-backend pyttsx3` | Offline system TTS |
| `--max-frames N` | Stop after N frames |
| `--config path` | Override config YAML |
| `--device auto\|cpu\|cuda\|mps` | Inference device |
| `--model path` | Override weights |

## Config highlights (`config.yaml`)

- **`tts.cooldown_seconds`** — default `2.25`; limits chatter
- **`tts.min_confidence`** — default `0.40`
- **`tts.class_priority`** — allowlist + ranking (person highest)
- **`tts.direction_bins`** — left/center/right fractions of frame width
- **`model.engine_path` / `fallback_path`** — point at V0.1 models

## Out of scope (later)

- Distance wording (V0.3)
- Full indoor whitelist productization (V0.4)
- Haptics / wearable packaging (parallel / V0.5)
- Cloud TTS (never planned for this stack)

## Design notes

- **Single top object** per utterance (YAGNI for V0.2)
- TTS queue **maxsize 1**: drop stale, keep newest
- Never call TTS on the camera thread
- Offline only: `pyttsx3` + system voice / espeak-ng
