# Webcam YOLO App

A small local web app that:

- opens your device webcam in the browser
- sends sampled frames to a local Python server
- runs YOLO object detection on those frames
- runs the `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` depth model on the same frame
- draws boxes and labels over people and common objects
- estimates how far the nearest detected object is from the camera, with a full-scene fallback when nothing reliable is detected

## What you get

- Runs on macOS or Windows
- Uses your browser for camera access, so it feels app-like but stays simple
- Uses Ultralytics YOLO with a small default model (`yolov8n.pt`)
- Uses a metric monocular depth model (`depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf`) for approximate distance in meters and feet
- Measures distance from the inner region of each detection box, then picks the nearest detected object
- Keeps frames on your machine by posting only to `http://127.0.0.1:5000`
- Defaults to hardware acceleration automatically when `cuda` or `mps` is available

## Requirements

- Python 3.9+
- Internet access the first time you run it, so the app can download both the YOLO and depth model weights

## Easiest launch

- macOS: double-click `run-webcam-yolo.command`
- Windows: double-click `run-webcam-yolo.bat`

Those launchers will:

- create a local virtual environment the first time
- install dependencies when needed
- start the server
- open the app in your default browser automatically

The first launch can take a few minutes because it may need to install Python packages and download both AI models.

## Manual setup

### macOS / Linux

```bash
cd webcam-yolo-app
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

### Windows PowerShell

```powershell
cd webcam-yolo-app
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Then open:

```text
http://127.0.0.1:5000
```

Click **Start Webcam**, allow camera access, and you should see boxes, labels, and a live nearest-distance readout once the first inference finishes.

## Helpful options

You can change the runtime behavior with environment variables:

```bash
YOLO_MODEL=yolov8s.pt
YOLO_DEVICE=auto
YOLO_IMAGE_SIZE=640
YOLO_CONFIDENCE=0.35
DEPTH_MODEL=depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf
DEPTH_DEVICE=auto
DEPTH_IMAGE_SIZE=384
DEPTH_BOX_PERCENTILE=15
DEPTH_FRAME_PERCENTILE=5
CAPTURE_MAX_WIDTH=640
CAPTURE_JPEG_QUALITY=0.72
TARGET_FPS=15
PORT=5000
```

Examples:

- Apple Silicon acceleration: `YOLO_DEVICE=mps DEPTH_DEVICE=mps python app.py`
- NVIDIA acceleration: `YOLO_DEVICE=cuda DEPTH_DEVICE=cuda python app.py`
- More accuracy but slower detection: `YOLO_MODEL=yolov8s.pt python app.py`
- Lower the reported object distance a bit: `DEPTH_BOX_PERCENTILE=10 python app.py`

## Speed tips

- The app now recomputes depth on every processed frame, so distance stays live instead of cached.
- If you want it faster, try `CAPTURE_MAX_WIDTH=512 DEPTH_IMAGE_SIZE=320 python app.py`
- The detection loop is capped at `15 FPS` by default. You can change that with `TARGET_FPS=10` or `TARGET_FPS=20`
- If you have a GPU, leaving `YOLO_DEVICE=auto` and `DEPTH_DEVICE=auto` is usually the best option

## Notes

- The browser samples frames instead of streaming every frame, which keeps the demo responsive on laptops.
- The overlay and distance readout are drawn in the browser, so the UI stays snappy even when inference takes a few hundred milliseconds.
- The distance number comes from a metric depth map produced by Depth Anything V2. For detected objects, the app samples the inner part of each bounding box and uses a low percentile of that depth region to estimate the nearest visible surface.
- If no detection has enough valid depth pixels, the app falls back to the nearest visible surface in the whole frame.
- The measurement is still an estimate, so it is useful for rough awareness and demos, not precise measurement.
- If the boxes look slightly off, keep the browser window at a normal shape and avoid unusual zoom levels.
