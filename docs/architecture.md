<!-- Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead -->
<!-- harness-round-12 -->
# Architecture Overview

## System Evolution

```mermaid
flowchart TB
    subgraph v01 [V0.1 Jetson Visual]
        cam[USBCamera_V4L2]
        det[TensorRT_YOLO]
        ovl[OverlayRenderer]
        disp[DisplayPort_Fullscreen]
        cam --> det --> ovl --> disp
    end

    subgraph v02 [V0.2 Audio]
        tts[TTS_Engine]
    end

    subgraph v03 [V0.3 Depth]
        depth[DepthModel]
    end

    det --> tts
    det --> depth
```

## V0.1 Pipeline

1. **Capture** — OpenCV reads frames from USB webcam via V4L2 (`/dev/video0`)
2. **Detect** — Ultralytics YOLO runs on TensorRT engine (`.engine`), falls back to `.pt`
3. **Overlay** — Bounding boxes drawn with class + percent label positioned under each box
4. **Display** — Fullscreen OpenCV window on DisplayPort-connected monitor

## V0.2 Pipeline (TTS navigation cues)

V0.2 is the standalone runtime. It owns camera capture, detection, overlay, display, depth, cue policy, and TTS implementations. V0.1 remains only as a historical baseline.

1. **Cue policy** (`cue_policy.py`) — filter by navigation allowlist + min confidence; map bbox center to `left` / `center` / `right`; rank by class priority; build one phrase per utterance
2. **Cooldown** — speak when cooldown elapsed **or** `(label, direction)` changes (avoids COCO spam)
3. **TTS worker** (`tts_engine.py`) — background thread + queue maxsize 1 (drop stale, keep newest); never blocks the detect loop
4. **Backends** — `log` (stdout `CUE: …` for CI/Mac) and `pyttsx3` (offline; `espeak-ng` on Jetson)

Headless path: `--no-display` still runs detection + speech. Display remains optional.

```mermaid
flowchart LR
    cam[USBCamera] --> det[YOLO]
    det --> ovl[Overlay]
    ovl --> disp[DisplayPort]
    det --> policy[CuePolicy]
    policy --> tts[TtsEngine]
```

Config lives in [`V0.2/config.yaml`](../V0.2/config.yaml). Shared detections use [`shared/detection_types.py`](../shared/detection_types.py).

## V0.3 Waveshare-only production pipeline

V0.3 narrows the live production path to one camera and one tested detector configuration. It accepts the Waveshare on Jetson CSI sensor 0 and rejects live USB/V4L2 camera paths. Recorded files and synthetic frames remain available for repeatable tests.

```mermaid
flowchart LR
    waveshare[Waveshare CSI0] --> roi[Forward ROI]
    roi --> yolo[YOLO11n TensorRT]
    yolo --> policy[Cue policy]
    policy --> tts[Offline TTS]
    yolo --> overlay[Optional diagnostic overlay]
    lidar[Future LiDAR ranging] -. planned fusion .-> policy
```

The production configuration is [`V0.3/config.yaml`](../V0.3/config.yaml). Learned monocular depth is disabled in that profile and isolated in [`V0.3/config.depth-eval.yaml`](../V0.3/config.depth-eval.yaml) for controlled indoor evaluation. A polished visual demonstration is outside the current V0.3 scope.

## Shared Components

- [`shared/detection_types.py`](../shared/detection_types.py) — `Detection` dataclass and label formatting used across versions

## Platform Notes

- **Development (Mac):** Test overlay and detection with V0.1 `--source tests/fixtures/bus.jpg`; V0.2 cues with `--tts-backend log --no-display`
- **Deployment (Jetson):** Export TensorRT engine on-device; run V0.1 from desktop session for DisplayPort; V0.2 adds `espeak-ng` + `pyttsx3` for spoken cues
