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

**Results and status (Ted's work, Oct–Nov 2026):**
- **Offline assistant:** [`local_assistant/docs/RESULTS.md`](local_assistant/docs/RESULTS.md). Model choice, test sets, detector hints, the vest bridge.
- **Campus LoRA:** [`training/lfm3_lora/RESULTS.md`](training/lfm3_lora/RESULTS.md) (what was done and found) and [`NEXT_STEPS.md`](training/lfm3_lora/NEXT_STEPS.md) (what's next).
- **Branches:** `main` is the team's Oct 31 state. `ted-nov-2026` has everything since: the vest bridge, the detector fixes, campus capture and the LoRA.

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

| Path | Description | Status (Nov 24) |
|------|-------------|-----------------|
| [`local-model-prototype-1/`](local-model-prototype-1/) | Mac webcam prototype (YOLO + depth via browser) | History |
| [`V0.1/`](V0.1/) | Legacy Jetson detection baseline retained for reference | History |
| [`V0.2/`](V0.2/) | Standalone live nav app: capture, world detect, depth HUD, TTS, power UI, autostart | Earlier version, kept as is |
| [`V0.3/`](V0.3/) | Waveshare-only production runtime using YOLO26n TensorRT and offline cues | **Current: the vest** |
| [`local_assistant/`](local_assistant/JETSON.md) | Offline LFM3-VL-2B assistant, shared YOLO26n observations, and typed questions | **Current: the answer model** |
| [`shared/`](shared/) | Depth, battery, telemetry, detection types | Shared code |
| [`docs/`](docs/) | Roadmap, architecture, **HANDOFF**, plans | Team notes |
| [`push_to_talk/`](push_to_talk/) | Push-to-talk with a cloud model (Gemini, needs internet); `local_assistant/` is the offline version | Side prototype |
| [`experiments/`](experiments/) | Side experiments (spatial assistant), not part of the device | Side experiments |
| [`training/lfm3_lora/`](training/lfm3_lora/README.md) | LoRA fine-tune of LFM3-VL-2B on campus photos from the vest | **Current: on the vest since Nov 24** |
| `models/`, `weights/`, `llama.cpp-src/` | Downloaded models and tools (not in git) | Local only |

## Current status (2026-11-09)

- **Jetson Orin Nano Super** uses YOLO26n FP16 TensorRT as its production detector. Compared with the existing YOLO11n engine, mean detector-call latency was 17.1% lower, with overall mAP50–95 improving from 41.11% to 42.80% on the same 500 COCO validation images. See the [evaluation](docs/YOLO26n_Evaluation_2026-11-04.md) for measurement limits and per-class differences.
- **V0.3** makes Waveshare CSI sensor 0 the only supported production camera and removes the ELP stereo camera from the production path.
- **Local assistant:** LFM3-VL-2B Q4_K_M now answers typed questions using a matched camera photo and confidence-filtered YOLO26n detections. Use **Ask locally** at `http://192.168.137.2:8080/` on the direct Ethernet connection. See the [Jetson setup](local_assistant/JETSON.md) and [communication verification](docs/YOLO26n_LLM_Communication_2026-11-04.md).
- The camera application, model server, and assistant bridge started automatically after the [November 9 reboot check](docs/Local_Assistant_Startup_2026-11-09.md). The initial interaction uses typed questions; live USB microphone/speaker tests remain pending.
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
