<!-- Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead -->
<!-- 2026-08-01 handoff refresh -->
# AI Powered Assistance — Roadmap

## Vision

Affordable, real-time wearable navigation aid for people with visual impairment. Live camera → spatial info (detect → audio → distance → later haptics), **on-device** on Jetson.

## Versions

| Version | Focus | Status |
|---------|-------|--------|
| `local-model-prototype-1/` | Mac webcam demo (YOLO + depth browser) | Complete |
| **V0.1** | Jetson: camera → YOLO/TRT → DP overlay | **Complete on hardware (2026-08-01)** |
| **V0.2** | TTS cues + live Jetson nav stack | **Live on hardware** — world model, CSI, depth HUD, power UI, autostart (see `docs/HANDOFF.md`) |
| **V0.3** | Depth packaging / distance-aware cues | **Partial** — metric depth already in V0.2 HUD; still need cue phrasing + reliability |
| **V0.4** | Indoor nav class discipline | **Partial** — YOLO-World nav vocab + priorities live; still tune false positives |
| V0.5 | Wearable form (headless, battery, mount) | Planned |
| V0.6+ | Haptics, field robustness | Planned |
| V1.0 | Capstone demo product | Planned |

## V0.2 live success criteria (met / partial)

| Criterion | State |
|-----------|--------|
| Spoken cue priority + L/C/R | Met (log or pyttsx3) |
| Nav-relevant classes incl. doors | Met (YOLO-World) |
| Non-blocking TTS | Met |
| Unit tests cue/tts | Met (28 tests) |
| CSI camera path | Met (IMX219 nvargus) |
| Distance on HUD | Met (Depth Anything metric) |
| Power FULL/LOW UI | Met (LOW: 0.5s infer + 25W when nvpmodel allows) |
| Autostart on boot | Implemented — verify after each reboot via `~/apa-autostart.log` |
| Speaker hardware | **Open** |
| Wide FOV camera | **Open** |

## Near-term priorities

1. Hardware: **wider camera + speaker**  
2. Confirm **autostart** every cold boot  
3. Tune world classes / conf to cut junk labels  
4. Speak distance in TTS phrases (not only HUD)  
5. Wearable power/mount  
6. Haptics spike  

## Agent continuity

**Always read `docs/HANDOFF.md` first.**  
Git: `https://github.com/edwardjoel05/AI_Powered_Assistance` · push/pull `main`.
