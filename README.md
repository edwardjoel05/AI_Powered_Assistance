# AI Powered Assistance

Affordable, real-time assistive navigation using edge AI — converting visual information into actionable guidance for people with visual impairment.

## Project structure

| Path | Description |
|------|-------------|
| [`local-model-prototype-1/`](local-model-prototype-1/) | Mac webcam prototype (YOLO + depth via browser) |
| [`V0.1/`](V0.1/) | Jetson Orin Nano: USB camera → TensorRT YOLO → DisplayPort overlay |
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