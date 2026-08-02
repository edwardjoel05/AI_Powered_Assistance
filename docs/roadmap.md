<!-- harness-round-12 / joy-2026-08-01 -->
# AI Powered Assistance — Roadmap

## Vision

Build an affordable, real-time wearable navigation aid for people with visual impairment. The device converts live camera input into actionable spatial information — starting with visual detection, then audio cues, then distance-aware guidance.

## Versions

| Version | Focus | Status |
|---------|-------|--------|
| `local-model-prototype-1/` | Mac webcam demo (YOLO + depth via browser) | Complete |
| **V0.1** | Jetson Orin Nano: USB camera → TensorRT YOLO → DisplayPort overlay | **Complete on hardware (2026-08-01)** |
| **V0.2** | Audio/TTS navigation cues from detection stream | **In progress** — plan: `docs/plans/v0.2-tts-navigation-cues.md` |
| V0.3 | Depth estimation and approximate distance | Planned |
| V0.4 | Indoor navigation class whitelist (doors, stairs, obstacles) | Planned |
| V0.5 | Wearable prototype (headless, portable power, compact form) | Planned |

## V0.1 Success Criteria

- Live USB camera feed on DisplayPort with bounding boxes
- Confidence shown as percent under each label (e.g. `chair 82%`)
- >= 15 FPS at 720p or >= 25 FPS at 640p on Jetson Orin Nano Dev Kit
- Hardware green: Orin Nano Super P3766, JP R36.4.x, `yolo11n.engine` on-device

## V0.2 Success Criteria

- Spoken cue for highest-priority detection with left/center/right
- Navigation class filter + cooldown (no COCO spam)
- Non-blocking TTS; headless+audio path works
- Unit tests for cue policy; Mac + Jetson run docs

## Near-term notes (Grok Build + Joy, 2026-08-01)

After V0.1 live demo, next engineering priorities:

1. Stabilize platform (power, heat, autostart)
2. Measure real FPS with C270
3. **V0.2 TTS** — speak top object + direction without looking at monitor
4. Class filtering for navigation-relevant labels
5. Parallel: haptics/GPIO vest path (not blocking V0.2)
6. Then V0.3 depth
