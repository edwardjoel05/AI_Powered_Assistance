<!-- Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead -->
<!-- 2026-09-15 V0.3 headless -->
# AI Powered Assistance — Roadmap

## Vision

Affordable, real-time wearable navigation aid for people with visual impairment. Live camera → spatial info (detect → audio → distance → later haptics), **on-device** on Jetson.

## Versions

| Version | Focus | Status |
|---------|-------|--------|
| `local-model-prototype-1/` | Mac webcam demo (YOLO + depth browser) | Complete |
| **V0.1** | Jetson: camera → YOLO/TRT → DP overlay | **Complete on hardware** |
| **V0.2** | TTS cues + live Jetson nav stack + HUD | **Frozen** — HUD / FULL-LOW power UI |
| **V0.3** | Headless spatial + local VLM/STT/TTS + GPIO PTT | **On `anthony_dev`** — CSI + DA-V2 Small + SLAM |
| **V0.4** | Indoor nav class discipline | Partial — YOLO-World vocab live; still tune FPs |
| V0.5 | Wearable form (battery, mount) | Planned (headless already in V0.3) |
| V0.6+ | Haptics, field robustness, stereo camera | Planned |
| V1.0 | Capstone demo product | Planned |

## V0.3 success criteria

| Criterion | State |
|----------|--------|
| Headless (no desktop render) | Implemented |
| Always MAXN_SUPER | Met in software (mode 2 only) |
| CSI IMX219 capture | Same path as V0.2 |
| RGB-D SLAM + object memory | Promoted into `V0.3/src/spatial/` |
| Spoken corridor distances | Spatial CuePolicy + arbiter |
| GPIO PTT (BOARD 18) | Implemented; pin overridable |
| Local STT / TTS / VLM | faster-whisper + espeak/pyttsx3 + loopback VLM |
| Structured run logs | `V0.3/runs/<timestamp>/` + `~/apa-v03.log` |
| Depth model reevaluate | After live logs — see `docs/depth-model-research.md` |

## Post-bring-up checkpoint

Once Jetson logs show combined YOLO + depth + SLAM + VLM load, reevaluate Indoor Base, UniDepth V2, Depth Pro, Metric3D v2. Do not swap the default in the dark.

## Agent continuity

**Always read `docs/HANDOFF.md` first.**  
Git: `https://github.com/edwardjoel05/AI_Powered_Assistance` · V0.3 on `anthony_dev`.
