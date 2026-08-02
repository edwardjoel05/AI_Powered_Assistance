#!/usr/bin/env bash
# harness-round-12
# Export YOLO model to TensorRT engine on Jetson Orin Nano.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
V0_1_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MODELS_DIR="${V0_1_ROOT}/models"

MODEL="${MODEL:-yolo11n.pt}"
IMGSZ="${IMGSZ:-640}"
DEVICE="${DEVICE:-0}"
HALF="${HALF:-1}"

mkdir -p "${MODELS_DIR}"

echo "=== Exporting TensorRT engine ==="
echo "Model: ${MODEL}"
echo "Output dir: ${MODELS_DIR}"
echo "Image size: ${IMGSZ}"

EXPORT_ARGS=(
  --model "${MODEL}"
  --output-dir "${MODELS_DIR}"
  --imgsz "${IMGSZ}"
  --device "${DEVICE}"
)

if [[ "${HALF}" == "1" ]]; then
  EXPORT_ARGS+=(--half)
fi

if [[ -f "${V0_1_ROOT}/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${V0_1_ROOT}/.venv/bin/activate"
fi

python3 - "${EXPORT_ARGS[@]}" <<'PY'
import argparse
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export YOLO to TensorRT engine")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workspace", type=float, default=2.0)
    parser.add_argument("--device", default="0")
    parser.add_argument("--half", action="store_true")
    return parser


def main(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model: {args.model}")
    model = YOLO(args.model)

    print("Exporting to TensorRT engine (this may take several minutes on Jetson)...")
    exported_path = Path(
        model.export(
            format="engine",
            imgsz=args.imgsz,
            batch=1,
            workspace=args.workspace,
            half=args.half,
            device=args.device,
            verbose=False,
        )
    )

    target_path = output_dir / exported_path.name
    if exported_path.resolve() != target_path.resolve():
        shutil.move(str(exported_path), str(target_path))

    print(f"TensorRT engine written to: {target_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
PY

echo
echo "Update config.yaml engine_path if the exported filename differs."
echo "Default expected path: ${MODELS_DIR}/yolo11n.engine"