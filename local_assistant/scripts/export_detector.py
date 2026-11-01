"""Convert the YOLO detector to ONNX so the Jetson can run it with OpenCV (no PyTorch).

Run once on a Mac that has `pip install -r requirements-detector.txt` done:

    python scripts/export_detector.py          # writes models/yolo11s.onnx (~38 MB)

Then copy it to the Jetson and set `detection.source: onnx` in config.yaml there:

    scp models/yolo11s.onnx ted@192.168.55.1:~/AI_Powered_Assistance/local_assistant/models/
"""

from pathlib import Path

from ultralytics import YOLO

MODELS = Path(__file__).resolve().parents[1] / "models"


def main() -> None:
    MODELS.mkdir(exist_ok=True)
    pt = MODELS / "yolo11s.pt"
    model = YOLO(str(pt))  # downloads the weights the first time
    out = model.export(format="onnx", imgsz=640, opset=12, simplify=False)
    print(f"ONNX model ready: {out}")


if __name__ == "__main__":
    main()
