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

## Shared Components

- [`shared/detection_types.py`](../shared/detection_types.py) — `Detection` dataclass and label formatting used across versions

## Platform Notes

- **Development (Mac):** Test overlay and detection logic with `--source video.mp4` or `--no-display`
- **Deployment (Jetson):** Export TensorRT engine on-device; run from desktop session for DisplayPort output