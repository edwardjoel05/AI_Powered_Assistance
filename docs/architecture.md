<!-- Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead -->
<!-- 2026-09-15 V0.3 headless -->
# Architecture Overview

## System Evolution

```mermaid
flowchart TB
    subgraph v01 [V0.1 Jetson Visual]
        cam[CSI_or_USB_Camera]
        det[YOLO_World_or_TRT]
        ovl[OverlayRenderer]
        disp[DisplayPort_Fullscreen]
        cam --> det --> ovl --> disp
    end

    subgraph v02 [V0.2 HUD]
        tts2[TTS_Engine]
        depth2[DepthHUD]
    end

    subgraph v03 [V0.3 Headless]
        depth3[DepthBackend]
        slam[RGBD_SLAM]
        gpio[GPIO18_PTT]
        stt[LocalSTT]
        vlm[LocalVLM]
        tts3[TTS_USB_Speaker]
        logs[RunLogger]
    end

    det --> tts2
    det --> depth2
    det --> depth3
    depth3 --> slam
    slam --> tts3
    gpio --> stt --> vlm --> tts3
```

## V0.1 Pipeline

1. **Capture** — OpenCV / nvargus CSI or USB V4L2
2. **Detect** — Ultralytics YOLO (TensorRT `.engine` or `.pt`)
3. **Overlay** — Bounding boxes on DisplayPort (V0.1/V0.2 only)

## V0.2 Pipeline (frozen)

Extends V0.1 with cue policy, TTS, depth HUD, FULL/LOW power UI.

## V0.3 Pipeline (current)

Headless. No OpenCV window. Always `nvpmodel -m 2`.

```mermaid
flowchart LR
  csi[CSI_IMX219] --> yolo[YOLO_World]
  csi --> depth[DepthBackend]
  yolo --> slam[RGBD_SLAM_WorldMap]
  depth --> slam
  depth --> cues[Corridor_cues]
  slam --> facts[Map_facts]
  gpio[GPIO18_PTT] --> stt[faster_whisper]
  mic[USB_mic] --> stt
  stt --> ask[Grounded_or_VLM]
  facts --> ask
  cues --> arbiter[Speech_arbiter]
  ask --> arbiter
  arbiter --> tts[TTS_USB_speaker]
  yolo --> logs[RunLogger]
  depth --> logs
  slam --> logs
```

1. CSI frames always read (never starve nvargus).
2. YOLO-World + Depth Anything V2 Metric Indoor (or stub).
3. Registered RGB-D Frame → SLAM + object memory.
4. Corridor obstacle cues (spoken metres) win over nav labels via the arbiter.
5. GPIO PTT records USB mic, transcribes locally, answers from the map or loopback VLM.
6. Every run writes `V0.3/runs/<timestamp>/` jsonl for headless debugging.

Config: [`V0.3/config.yaml`](../V0.3/config.yaml). Depth choices: [`docs/depth-model-research.md`](depth-model-research.md).

## Shared Components

- [`shared/detection_types.py`](../shared/detection_types.py)
- [`shared/depth_estimate.py`](../shared/depth_estimate.py)
- [`shared/battery_monitor.py`](../shared/battery_monitor.py)
- [`shared/jetson_telemetry.py`](../shared/jetson_telemetry.py)

## Platform Notes

- **Development (Mac):** `pytest V0.3/tests`; smoke with `--depth-backend stub --tts-backend log`
- **Deployment (Jetson):** `V0.3/scripts/run_live.sh` + `apa-v03.service` (no X11)
