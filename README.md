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

## Team

| Name | Role |
|------|------|
| **Anthony M. DiTano** | Captain · hardware / Jetson · primary author of V0.1/V0.2 edge stack in this repo |
| Ted Joel | Teammate (GitHub org/repo host) |
| An Phan | Teammate |
| Dr. Maggie Wang | Advisor |

Git history and source-file headers record implementation authorship.

## Project structure

| Path | Description |
|------|-------------|
| [`V0.2/`](V0.2/) | **Live nav app (current):** world detect, depth HUD, TTS cues, power UI, autostart |
| [`local_assistant/`](local_assistant/) | **Offline voice assistant (current, branch `local-llm`):** push-to-talk questions answered by a local vision-language model on the Jetson; start with its [README](local_assistant/README.md) |
| [`shared/`](shared/) | Depth, battery, telemetry, detection types (used by V0.2 and local_assistant) |
| [`docs/`](docs/) | Roadmap, architecture, **HANDOFF**, plans |
| [`V0.1/`](V0.1/) | Earlier version: Jetson capture + detector + overlay + display (V0.2 builds on it) |
| [`push_to_talk/`](push_to_talk/) | Push-to-talk with a cloud model (Gemini, needs internet); `local_assistant/` is the offline version |
| [`experiments/`](experiments/) | Side experiments (spatial assistant), not part of the device |
| [`local-model-prototype-1/`](local-model-prototype-1/) | First Mac webcam prototype (YOLO + depth via browser) |

## Current status (2026-08-01)

- **Jetson Orin Nano Super** running **V0.2 live**: CSI IMX219, YOLO-World (doors/stairs/…), depth distance HUD, battery/temp/watts, FULL/LOW power, pause/desktop/shutdown UI, boot autostart.
- Still needed: **wider camera**, **speaker**, wearable packaging, haptics later.

## Quick start

### Mac (tests / headless smoke)

```bash
cd V0.2
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r ../V0.1/requirements-jetson.txt
python ../V0.1/scripts/download_test_model.py
pytest tests/ -q
python src/main.py --source ../V0.1/tests/fixtures/bus.jpg --no-display --tts-backend log --max-frames 10
```

### Jetson (live)

```bash
# from Mac: find board
./V0.2/scripts/find_jetson.sh
ssh aditano@aditano-desktop.local

bash ~/AI_Powered_Assistance/V0.2/scripts/run_live.sh --tts-backend log
```

Full setup, power modes, and deploy notes: **`docs/HANDOFF.md`**.

## Roadmap

See [`docs/roadmap.md`](docs/roadmap.md). High level: V0.1 see → V0.2 hear → depth/whitelist polish → wearable → haptics → V1 demo.
