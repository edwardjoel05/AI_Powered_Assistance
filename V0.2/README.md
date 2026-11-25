<!-- Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead -->
# V0.2 — Standalone live navigation stack

Standalone Jetson application for camera capture, detection, depth, spoken navigation cues, telemetry, and the operator HUD. V0.2 does not import code, models, or environments from V0.1.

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
    camera.py                # CSI, USB, image, video, synthetic capture
    detector.py              # YOLO-World, PyTorch YOLO, TensorRT YOLO
    display.py / overlay.py  # HUD, controls, boxes, distance labels
  tests/
```

Shared: `../shared/{depth_estimate,battery_monitor,jetson_telemetry,detection_types}.py`. These are version-neutral project libraries; no V0.1 runtime dependency remains.

## Setup

### Mac (dev / pytest)

```bash
cd V0.2
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -q
```

### Jetson

Use the V0.2-owned environment. JetPack's system OpenCV/GStreamer bindings are inherited with `--system-site-packages`:

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
sudo apt-get install -y espeak-ng espeak-ng-data   # optional real speech
export PYTHONPATH=/usr/lib/python3.10/dist-packages:$PYTHONPATH
```

Install NVIDIA's JetPack-compatible CUDA PyTorch wheel before running `pip install -r requirements.txt`. Do not allow pip to replace it with a generic PyPI build.

Weights (download once on device; **not in git**):

- `models/yolov8s-worldv2.pt` (world backend)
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
  --source tests/fixtures/bus.jpg \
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

### Primary forward-path profile (Waveshare mono camera)

`config.waveshare.yaml` selects the approximately 150-degree-FOV CSI camera,
the local YOLO11n TensorRT engine, a central forward-path ROI, no software depth
model, and the live-switchable 25 W power mode. No API key or network connection
is required.

```bash
python -u src/main.py --config config.waveshare.yaml --device cuda
```

Compare camera capture rates and save one frame from each source after stopping
the kiosk app so CAM0 is free:

```bash
python scripts/benchmark_cameras.py \
  --source csi0 --source stereo:1:left --source stereo:1:right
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
| `--roi x1,y1,x2,y2` | Normalized detector crop, for example `0.15,0,0.85,1` |

## Config highlights (`config.yaml`)

- `camera.source: csi0`
- `model.backend: world` + `classes:` nav list (door, stairs, …)
- `model.detection_roi` optionally limits detection to the forward path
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
