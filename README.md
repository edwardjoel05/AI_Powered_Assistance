<!-- Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead -->
<!-- handoff 2026-08-01 -->
# AI Powered Assistance

Affordable, real-time assistive navigation using edge AI — converting visual information into actionable guidance for people with visual impairment.

## Start here (humans + agents)

| Doc | Why |
|-----|-----|
| **[`docs/HANDOFF.md`](docs/HANDOFF.md)** | **Full continuity** — hardware, what’s live, power caveats, run/deploy |
| [`docs/jetson-access.md`](docs/jetson-access.md) | Find the Jetson if DHCP IP changes |
| [`docs/roadmap.md`](docs/roadmap.md) | Version milestones |
| [`docs/architecture.md`](docs/architecture.md) | System sketch |

**GitHub (canonical):** https://github.com/edwardjoel05/AI_Powered_Assistance (`main`)

## Team & authorship

| Name | Role |
|------|------|
| **Anthony M. DiTano** | Captain · hardware / Jetson · primary author of V0.1/V0.2 edge stack in this repo |
| Ted Joel | Teammate (GitHub org/repo host) |
| An Phan | Teammate |
| Dr. Maggie Wang | Advisor |

See **[`AUTHORS.md`](AUTHORS.md)** and **[`.github/CODEOWNERS`](.github/CODEOWNERS)**. Source files carry Anthony DiTano author headers on paths he implemented.

## Project structure

| Path | Description |
|------|-------------|
| [`local-model-prototype-1/`](local-model-prototype-1/) | Mac webcam prototype (YOLO + depth via browser) |
| [`V0.1/`](V0.1/) | Legacy Jetson detection baseline retained for reference |
| [`V0.2/`](V0.2/) | Standalone live nav app: capture, world detect, depth HUD, TTS, power UI, autostart |
| [`V0.3/`](V0.3/) | Waveshare-only production runtime using YOLO26n TensorRT and offline cues |
| [`docs/`](docs/) | Roadmap, architecture, **HANDOFF**, plans |
| [`shared/`](shared/) | Depth, battery, telemetry, detection types |

## Current status (2026-11-04)

- **Jetson Orin Nano Super** uses YOLO26n FP16 TensorRT as its production detector. Compared with the existing YOLO11n engine, mean detector-call latency was 17.1% lower, with overall mAP50–95 improving from 41.11% to 42.80% on the same 500 COCO validation images. See the [evaluation](docs/YOLO26n_Evaluation_2026-11-04.md) for measurement limits and per-class differences.
- **V0.3** makes Waveshare CSI sensor 0 the only supported production camera and removes the ELP stereo camera from the production path.
- Learned monocular depth is retained only as an indoor evaluation profile; LiDAR or another ranging sensor is planned for safety-critical metric distance.
- Still needed: ranging-sensor integration, reliable speaker connection, wearable packaging, and haptics.

## Quick start

### Development tests / headless smoke

```bash
cd V0.3
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -q
python src/main.py --source tests/fixtures/bus.jpg --no-display --tts-backend log --max-frames 10
```

### Jetson (live)

```bash
# from Mac: find board
./V0.3/scripts/find_jetson.sh
ssh aditano@aditano-desktop.local

bash ~/AI_Powered_Assistance/V0.3/scripts/run_live.sh --tts-backend log
```

Full setup, power modes, and deploy notes: **`docs/HANDOFF.md`**.

## Roadmap

See [`docs/roadmap.md`](docs/roadmap.md). High level: V0.1 see → V0.2 hear → depth/whitelist polish → wearable → haptics → V1 demo.
