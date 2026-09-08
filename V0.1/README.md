<!-- Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead -->
<!-- harness-round-12 -->
# V0.1 — Jetson Orin Nano Object Detection

Real-time USB camera object detection with bounding boxes and percent-confidence labels on a DisplayPort monitor.

## What it does

1. Captures video from a USB webcam via V4L2 (`/dev/video0`)
2. Runs YOLO object detection (TensorRT `.engine` preferred, `.pt` fallback)
3. Draws bounding boxes with labels **under** each box (e.g. `chair 82%`)
4. Displays fullscreen on a DisplayPort-connected monitor

## Hardware

- Jetson Orin Nano Developer Kit (8GB)
- JetPack 6.x (L4T R36+)
- USB webcam
- Monitor connected via DisplayPort

## Setup

```bash
cd V0.1
chmod +x scripts/*.sh
./scripts/setup_jetson.sh
```

Verify the camera:

```bash
v4l2-ctl --list-devices
```

## Export TensorRT engine

Export on the Jetson (engines are device-specific):

```bash
./scripts/export_model.sh
```

This writes `models/yolo11n.engine`. Update `config.yaml` if the filename differs.

Optional environment overrides:

```bash
MODEL=yolo11n.pt IMGSZ=640 HALF=1 ./scripts/export_model.sh
```

## Run

From the `V0.1` directory with the virtual environment active:

```bash
source .venv/bin/activate
python src/main.py
```

### Options

| Flag | Description |
|------|-------------|
| `--source 0` | USB camera index (default from config) |
| `--source path/to/video.mp4` | Video file for testing |
| `--source tests/fixtures/bus.jpg` | Committed still-image fixture (repeats each frame) |
| `--source synthetic` | Built-in test pattern (no camera needed) |
| `--no-display` | Headless mode (console FPS/detection logging only) |
| `--max-frames N` | Stop after N frames |
| `--device cuda` | Inference device (`cuda` on Jetson, `cpu`/`mps` for dev) |
| `--model path/to/model.pt` | Override model path |

### Examples

```bash
# Live USB camera with fullscreen DisplayPort output
python src/main.py

# Headless benchmark for 30 frames
python src/main.py --no-display --max-frames 30 --source synthetic

# Test with a video file
python src/main.py --source /path/to/clip.mp4 --no-display --max-frames 60
```

Press `q` to quit when the display window is open.

## Performance targets

On Jetson Orin Nano Dev Kit with `yolo11n` TensorRT engine:

- **>= 15 FPS** at 1280x720 capture
- **>= 25 FPS** at 640x480 capture

Tune `config.yaml` resolution and `model.image_size` if needed.

## Configuration

Edit [`config.yaml`](config.yaml):

- `camera` — device index, resolution, MJPEG fourcc
- `model` — engine path, fallback weights, confidence/IoU thresholds
- `display` — window name, fullscreen, FPS HUD

## Development on Mac

YOLO inference and overlay logic can be tested without Jetson hardware:

```bash
pip install -r requirements-jetson.txt
python scripts/download_test_model.py
python src/main.py --source synthetic --no-display --max-frames 5 --device cpu
pytest tests/
```

The model-download command stores `yolov8n.pt` in the ignored prototype-model path used by the integration tests. Model weights are not stored in Git.

TensorRT export and DisplayPort fullscreen require the Jetson.

## Project layout

```
V0.1/
  config.yaml
  requirements-jetson.txt
  scripts/
    setup_jetson.sh
    export_model.sh
  src/
    main.py
    camera.py
    detector.py
    overlay.py
    display.py
  models/
  tests/
```
