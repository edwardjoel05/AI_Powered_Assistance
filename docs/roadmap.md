# AI Powered Assistance — Roadmap

## Vision

Build an affordable, real-time wearable navigation aid for people with visual impairment. The device converts live camera input into actionable spatial information — starting with visual detection, then audio cues, then distance-aware guidance.

## Versions

| Version | Focus | Status |
|---------|-------|--------|
| `local-model-prototype-1/` | Mac webcam demo (YOLO + depth via browser) | Complete |
| **V0.1** | Jetson Orin Nano: USB camera → TensorRT YOLO → DisplayPort overlay | In progress |
| V0.2 | Audio/TTS navigation cues from detection stream | Planned |
| V0.3 | Depth estimation and approximate distance | Planned |
| V0.4 | Indoor navigation class whitelist (doors, stairs, obstacles) | Planned |
| V0.5 | Wearable prototype (headless, portable power, compact form) | Planned |

## V0.1 Success Criteria

- Live USB camera feed on DisplayPort with bounding boxes
- Confidence shown as percent under each label (e.g. `chair 82%`)
- >= 15 FPS at 720p or >= 25 FPS at 640p on Jetson Orin Nano Dev Kit