<!-- harness-round-12 -->
# AI Powered Assistance

Affordable, real-time assistive navigation using edge AI — converting visual information into actionable guidance for people with visual impairment.

## Project structure

| Path | Description |
|------|-------------|
| [`local-model-prototype-1/`](local-model-prototype-1/) | Mac webcam prototype (YOLO + depth via browser) |
| [`V0.1/`](V0.1/) | Jetson Orin Nano: USB camera → TensorRT YOLO → DisplayPort overlay |
| [`V0.2/`](V0.2/) | TTS navigation cues (priority + direction + non-blocking speech) |
| [`docs/`](docs/) | Cross-version roadmap, architecture, and plans |
| [`shared/`](shared/) | Shared types and utilities across versions |

## Roadmap

See [`docs/roadmap.md`](docs/roadmap.md) for version milestones (V0.1 through V0.5).

## Quick start (V0.1)

On the Jetson Orin Nano:

```bash
cd V0.1
./scripts/setup_jetson.sh
./scripts/export_model.sh
python src/main.py
```

See [`V0.1/README.md`](V0.1/README.md) for full setup and usage.

## Quick start (V0.2 TTS)

Mac headless smoke (log backend, no speakers required):

```bash
cd V0.2
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r ../V0.1/requirements-jetson.txt
pytest tests/ -q
python src/main.py --source ../V0.1/tests/fixtures/bus.jpg --no-display --tts-backend log --max-frames 10
```

See [`V0.2/README.md`](V0.2/README.md) for Jetson audio setup (`espeak-ng` + `pyttsx3`).