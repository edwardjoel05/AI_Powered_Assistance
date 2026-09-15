<!-- Author: Edward (Ted) Joel (Villanova ECE) -->
# Pipeline — Inputs, Outputs, and Models

End-to-end data path for the live nav stack as implemented in `V0.2/`. Stage numbering
matches the order work happens inside one iteration of the main loop. Values below are
the live defaults in [`V0.2/config.yaml`](../V0.2/config.yaml).

## Overview

```mermaid
flowchart TB
    cam["1 · Capture<br/>FrameSource — CSI nvargus<br/>1280×720 @ 30fps BGR"]
    det["2 · Detection<br/>YOLO-World v2 (open-vocab)<br/>47-class nav prompt set"]
    dep["3 · Depth<br/>Depth-Anything-V2-Metric-Indoor-S<br/>dense metric map → per-box metres"]
    pol["4 · Cue policy<br/>cue_policy.py — deterministic rules"]
    tts["5 · Speech<br/>pyttsx3 → espeak-ng"]
    spk(["Speaker"])
    hud["6 · Overlay + HUD<br/>DisplayPort fullscreen"]
    pwr["Power gate<br/>FULL / LOW"]

    cam -->|"ndarray (720,1280,3) uint8"| det
    det -->|"list[Detection]"| dep
    det -->|"list[Detection]"| pol
    dep -->|"per_detection_meters"| pol
    dep -->|"distance_estimate"| hud
    det -->|"boxes + labels"| hud
    pol -->|"phrase str"| tts
    tts -->|"PCM audio"| spk
    pwr -.->|"gates stages 2 and 3"| det
    pwr -.->|"gates stages 2 and 3"| dep
```

## Stage detail

### 1 · Capture — `V0.1/src/camera.py`

| | |
|---|---|
| **Input** | CSI sensor (default), USB/V4L2, video file, still image, or synthetic pattern |
| **Output** | `numpy.ndarray`, shape `(720, 1280, 3)`, BGR, uint8 |
| **Model** | None |

`FrameSource` resolves four source families. The live default is `source: csi0`, which
builds an nvargus GStreamer pipeline:

```
nvarguscamerasrc sensor-id=0 → nvvidconv → videoconvert → appsink drop=1
```

at 1280×720 @ 30fps. File, image, and synthetic sources exist so the stack runs on a Mac
with no camera attached, which is what makes the test suite hardware-free.

### 2 · Object detection — `V0.1/src/detector.py`

| | |
|---|---|
| **Input** | BGR frame from stage 1 |
| **Output** | `list[Detection]` + `inference_ms` |
| **Model** | YOLO-World v2 small (`yolov8s-worldv2.pt`), open-vocabulary |
| **Params** | `imgsz 640`, `conf 0.18`, `iou 0.45`, `every_n_frames 4` |

Two selectable backends via `model.backend`. Live setting is `world`.

- **`world`** — YOLO-World v2, open-vocabulary. Class names are supplied as text prompts
  at load time, so the vocabulary is navigation-specific (`stairs`, `handrail`,
  `glass door`, `crosswalk`, `escalator`) without any retraining. 47 prompts configured.
- **`coco`** — YOLO11n compiled to a TensorRT `.engine`, `.pt` fallback. Fixed 80-class
  COCO vocabulary, faster, but has no word for most things that matter here.

The open-vocab choice is why `conf_threshold` is 0.18 rather than the 0.35 used in V0.1.
Prompt-driven classes score lower than trained COCO classes, so the bar is set lower at
detection and confidence is filtered again downstream in stage 4.

`Detection` is defined once in `shared/detection_types.py` and is the common currency
between stages: label, confidence, bounding box.

### 3 · Depth estimation

| | |
|---|---|
| **Input** | BGR frame + `list[Detection]` |
| **Output** | `distance_estimate` (nearest, m), `per_detection_meters`, `depth_inference_ms` |
| **Model** | `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` |
| **Params** | `image_size 384`, `box_percentile 18`, `frame_percentile 5`, `every_n_frames 4` |

Monocular, single RGB frame in, dense depth map out. No stereo baseline, no calibration
rig, no second camera.

This is the **metric indoor fine-tune**, so output is in metres directly rather than the
affine-invariant inverse depth the base Depth Anything model produces. The `-Small-`
variant is the ViT-S encoder, chosen for inference cost on the Orin Nano.

Dense map to per-object scalar is a **percentile reduction**, not a centre-pixel sample.
Taking the 18th percentile of depth pixels inside each box approximates the nearest
surface of the obstacle while rejecting outliers, which a `min()` would latch onto. The
5th percentile across the whole frame gives the nearest-anything estimate for the HUD.

### 4 · Cue policy — `V0.2/src/cue_policy.py`

| | |
|---|---|
| **Input** | `list[Detection]`, frame width, distances, current time |
| **Output** | One phrase string, or nothing |
| **Model** | None — deterministic rules |
| **Params** | `cooldown 2.5s`, `min_confidence 0.22`, bins at `0.33 / 0.67` |

The decision layer, and the only stage with no model and no hardware dependency. Four
steps:

1. **Filter** — drop anything outside the navigation allowlist or below `min_confidence`
2. **Direction** — bbox centre x ÷ frame width → `left` (<0.33), `center`, `right` (>0.67)
3. **Rank** — sort by `class_priority`, then confidence, then box area; take the top one
4. **Gate** — emit if cooldown elapsed **or** `(label, direction)` changed

Priority encodes the assistive-navigation intent directly: egress and hazards outrank
furniture. `stairs` 120, `step` 115, `open door` 110, `person` 95, `chair` 55,
`bottle` 15. Phrase template is `{label} {direction}`, producing `"stairs ahead"`,
`"person on the left"`. One utterance per speech event.

Pure functions throughout, which is why the unit tests run with no camera, no GPU, and
no audio device.

### 5 · Speech — `V0.2/src/tts_engine.py`

| | |
|---|---|
| **Input** | Phrase string |
| **Output** | Audio to default device, or `CUE:` on stdout |
| **Model** | Formant synthesis, `espeak-ng` driven by `pyttsx3` |
| **Params** | `rate 175`, `volume 1.0`, `queue_maxsize 1` |

Background thread behind a queue of `maxsize=1`. A new phrase arriving while one is
pending replaces it, so the system speaks the newest cue rather than working through a
backlog. The detect loop never blocks on audio.

The `log` backend substitutes stdout for the speaker, which is what CI and Mac
development use. Offline synthesis throughout — no cloud TTS, no network dependency.

### 6 · Overlay and HUD

| | |
|---|---|
| **Input** | Frame, detections, distances, board telemetry |
| **Output** | Fullscreen composite over DisplayPort |
| **Model** | None |

Boxes and labels, nearest-object distance and per-box distances, battery percentage,
CPU/GPU temperature, board wattage, power-mode toggle. Controls: `SPACE` pause,
`L` mode, `Q` desktop, `S` shutdown (2-tap).

Battery comes from an INA219 on I²C bus 7, address `0x41`, reading 3S LiPo pack voltage
and mapping 9.6V–12.6V to a percentage. Jetson GPIO alone cannot report charge state.

Optional: `--no-display` runs capture, detect, depth, and speech headless.

## Cross-cutting: power gating

Stages 2 and 3 are the expensive ones and are rate-limited rather than run every frame.

| | FULL | LOW |
|---|---|---|
| Gating | frame-count | time-based |
| Detect | every frame | every 0.5s |
| Depth | every 2nd frame | every 0.5s |
| nvpmodel | 2 (MAXN_SUPER) | 1 (25W) |

Between heavy passes the loop reuses the last detections and distances, so the display
stays live at capture framerate while inference runs slower.

> Mode 3 (7W) and mode 0 (15W) both require a reboot to enter on this Super image, so
> neither is usable from the live UI toggle. See [`HANDOFF.md`](HANDOFF.md).

## Not yet implemented

- **3D scene mapping.** Depth is computed per frame and reduced to per-box scalars.
  Nothing accumulates geometry across frames or maintains a persistent scene
  representation. Noted here because it appears in planning discussion.
- **Distance in spoken cues.** Distances reach the HUD but not the phrase builder.
  `phrase_template` has no distance field.
- **Depth-aware ranking.** Stage 4 ranks by box area as a proximity proxy, even though
  metric distance is available at that point in the loop. A distant high-priority object
  can currently outrank a near one.
- **Direction-bin hysteresis.** The gate in step 4 fires on any `(label, direction)`
  change, so an object near a 0.33 / 0.67 boundary re-triggers speech on every bin flip.
