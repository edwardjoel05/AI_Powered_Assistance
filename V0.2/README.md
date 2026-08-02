<!-- Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead -->
# V0.2 — Live nav stack (TTS + depth HUD + power UI)

Spoken navigation cues and Jetson UI for assistive guidance. Builds on **V0.1** capture/detect/display.

> **Agents:** also read **[`../docs/HANDOFF.md`](../docs/HANDOFF.md)** for hardware, power caveats, autostart, deploy.

## What’s in this version (2026-08-01 live)

1. Camera → detector (YOLO-World open-vocab **or** COCO/TRT) → optional overlay  
2. Cue policy: priority + left/center/right + cooldown → non-blocking TTS  
3. Metric **depth HUD** (nearest + per-box distance)  
4. **Battery %**, CPU/GPU temp, board watts  
5. **FULL / LOW** power toggle (LOW: heavy infer every 0.5s + 25W nvpmodel when allowed)  
6. Pause · Desktop exit · Shutdown (2-tap)  
7. Boot autostart scripts (`scripts/run_live.sh`, desktop + systemd unit files)

## Layout

```
V0.2/
  config.yaml
  requirements.txt
  scripts/
    run_live.sh              # Jetson launch + lock + display wait
    find_jetson.sh           # Mac: rediscover board via mDNS/MAC
    setup_tts.sh
    apa-v02.desktop          # GNOME autostart
    apa-v02-system.service   # system graphical.target unit
  src/
    main.py                  # full loop
    cue_policy.py
    tts_engine.py
    _v01_import.py           # loads V0.1 modules without drift
    camera.py / detector.py / display.py / overlay.py  # re-exports
  tests/
```

Shared: `../shared/{depth_estimate,battery_monitor,jetson_telemetry,detection_types}.py`

## Setup

### Mac (dev / pytest)

```bash
cd V0.2
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -r ../V0.1/requirements-jetson.txt
pytest tests/ -q
```

### Jetson

Prefer V0.1 venv + system OpenCV:

```bash
source ../V0.1/.venv/bin/activate
pip install pyttsx3 pyyaml  # if missing
sudo apt-get install -y espeak-ng espeak-ng-data   # optional real speech
export PYTHONPATH=/usr/lib/python3.10/dist-packages:$PYTHONPATH
```

Weights (download once on device; **not in git**):

- `../V0.1/models/yolov8s-worldv2.pt` (world backend)
- optional `yolo11n.engine` for COCO/TRT backend
- HF Depth Anything cache under `~/.cache/huggingface`

## Run

### Unit tests

```bash
pytest tests/ -q
```

### Mac headless smoke

```bash
python src/main.py \
  --source ../V0.1/tests/fixtures/bus.jpg \
  --no-display --tts-backend log --max-frames 10
```

### Jetson live (recommended)

```bash
bash scripts/run_live.sh --tts-backend log
# real speech when speaker present:
bash scripts/run_live.sh
```

Manual:

```bash
export DISPLAY=:0 PYTHONPATH=/usr/lib/python3.10/dist-packages:$PYTHONPATH
python -u src/main.py --source csi0 --device cuda
```

## On-screen controls

| Input | Action |
|-------|--------|
| SPACE / PAUSE | Freeze processing |
| L / → LOW·FULL | Power mode |
| Q / DESKTOP | Exit app to desktop |
| S / SHUTDOWN | Tap twice in 3s to `shutdown -h now` |

## CLI flags

| Flag | Description |
|------|-------------|
| `--source csi0` | Jetson CSI CAM0 (nvargus) |
| `--source 0` | USB V4L2 index |
| `--source path.jpg` | Still image |
| `--no-display` | Headless |
| `--no-tts` / `--tts-backend log\|pyttsx3` | Speech control |
| `--no-depth` | Skip depth model |
| `--max-frames N` | Finite run |
| `--device auto\|cpu\|cuda\|mps` | Torch device |
| `--model path` | Override weights |

## Config highlights (`config.yaml`)

- `camera.source: csi0`
- `model.backend: world` + `classes:` nav list (door, stairs, …)
- `depth.enabled` + HF model id
- `power.low_frame_interval_s: 0.5`, `nvpmodel_low: 1` (25W), `nvpmodel_full: 2`
- `battery.i2c_bus: 7`, `i2c_addr: "0x41"`
- `tts.*` cooldown / priority / bins

## Power notes

- LOW never long-sleeps the CSI pipeline (starves nvargus).  
- **7W nvpmodel needs reboot** — not used for UI toggle. See HANDOFF.

## Out of scope (later)

- Wearable mount / all-day battery  
- Haptics  
- Cloud anything
