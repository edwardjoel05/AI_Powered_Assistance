Webcam YOLO + Depth Estimation Demo
====================================

This app runs real-time object detection (YOLOv8) and depth estimation
(Depth Anything V2) on your webcam feed, all locally on your machine.


How to Run
----------

macOS:
  Double-click "run-webcam-yolo.command" or run it from a terminal:

    ./run-webcam-yolo.command

Windows:
  Double-click "run-webcam-yolo.bat" or run it from a command prompt:

    run-webcam-yolo.bat

The launcher will:
  1. Create a Python virtual environment (.venv) if one does not exist
  2. Install all required dependencies
  3. Start the local Flask server on http://127.0.0.1:5000
  4. Open your browser to the app

On the first run, the depth model weights will be downloaded from
HuggingFace (~100 MB). This only happens once.


Requirements
------------
- Python 3.9 or later
- A webcam
- An internet connection (first run only, to download model weights)
