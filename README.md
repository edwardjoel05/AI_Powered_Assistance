<!-- Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead -->
<!-- handoff 2026-09-15 -->
# AI Powered Assistance

Affordable, real-time assistive navigation using edge AI — converting visual information into actionable guidance for people with visual impairment.

## Start here (humans + agents)

| Doc | Why |
|-----|-----|
| **[`docs/HANDOFF.md`](docs/HANDOFF.md)** | **Full continuity** — hardware, what’s live, power caveats, run/deploy |
| [`docs/v0.3-overview.md`](docs/v0.3-overview.md) | **What V0.3 does** — system diagram and behavior |
| [`docs/jetson-access.md`](docs/jetson-access.md) | Find the Jetson if DHCP IP changes |
| [`docs/roadmap.md`](docs/roadmap.md) | Version milestones |
| [`docs/architecture.md`](docs/architecture.md) | System sketch across versions |
| [`docs/depth-model-research.md`](docs/depth-model-research.md) | Depth model default + reevaluate notes |

**GitHub (canonical):** https://github.com/edwardjoel05/AI_Powered_Assistance (`main`)  
**Play branch:** `anthony_dev` (V0.3 work; do not merge until asked)

## Team

| Name | Role |
|------|------|
| **Anthony M. DiTano** | Captain · hardware / Jetson · primary author of V0.1–V0.3 edge stack in this repo |
| Ted Joel | Teammate (GitHub org/repo host) |
| An Phan | Teammate |
| Dr. Maggie Wang | Advisor |

Git history and source-file headers record implementation authorship.

## Project structure

| Path | Description |
|------|-------------|
| [`local-model-prototype-1/`](local-model-prototype-1/) | Mac webcam prototype (YOLO + depth via browser) |
| [`V0.1/`](V0.1/) | Jetson capture + detector + overlay + display (frozen) |
| [`V0.2/`](V0.2/) | Frozen live nav app: world detect, depth HUD, TTS cues, power UI |
| [`V0.3/`](V0.3/) | **Current:** headless spatial assistant (SLAM, GPIO PTT, local VLM/STT/TTS) |
| [`docs/`](docs/) | Roadmap, architecture, **HANDOFF**, plans |
| [`shared/`](shared/) | Depth, battery, telemetry, detection types |

## Current status (2026-09-15)

- **V0.3** on branch `anthony_dev`: headless (no desktop UI), always MAXN_SUPER, CSI IMX219, metric depth, RGB-D SLAM, GPIO BOARD-18 PTT, USB mic/speaker, local VLM/STT/TTS, structured `runs/` logs.
- Hardware arriving: USB mic, USB speaker, physical button (wire to GPIO 18 or change config). Camera stays CSI for now.
- Reevaluate depth models after live combined-load logs (`docs/depth-model-research.md`).

## Quick start

### Mac (tests / headless smoke)

```bash
cd V0.3
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -q
python src/main.py --source ../V0.1/tests/fixtures/bus.jpg \
  --tts-backend log --depth-backend stub --no-stt --no-vlm --no-gpio --max-frames 10
```

### Jetson (live)

```bash
./V0.3/scripts/find_jetson.sh
ssh aditano@aditano-desktop.local
bash ~/AI_Powered_Assistance/V0.3/scripts/run_live.sh
tail -f ~/apa-v03.log
```

Full setup: **`docs/HANDOFF.md`**.
