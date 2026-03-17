#!/usr/bin/env bash

set -euo pipefail

WORKSPACE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${YOLO_JETSON_IMAGE:-ultralytics/ultralytics:latest-jetson-jetpack4}"
CAMERA_DEVICE="${CAMERA_DEVICE:-/dev/video0}"
CAMERA_SOURCE="${CAMERA_SOURCE:-0}"

if [[ ! -e "$CAMERA_DEVICE" ]]; then
  echo "Camera device not found: $CAMERA_DEVICE" >&2
  exit 1
fi

mkdir -p "$WORKSPACE_DIR/models"

echo "Allowing local root X11 access for the Docker container..."
xhost +local:root >/dev/null 2>&1 || true

echo "Pulling YOLO Jetson image if needed: $IMAGE"
sudo docker image inspect "$IMAGE" >/dev/null 2>&1 || sudo docker pull "$IMAGE"

sudo docker run --rm -it \
  --ipc=host \
  --network host \
  --runtime=nvidia \
  --device "$CAMERA_DEVICE:/dev/video0" \
  -e DISPLAY="${DISPLAY:-:0}" \
  -e QT_X11_NO_MITSHM=1 \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v "$WORKSPACE_DIR:/workspace" \
  "$IMAGE" \
  python3 /workspace/scripts/yolo26_webcam_demo.py \
    --model /workspace/models/yolo26n.engine \
    --fallback-model yolo26n.pt \
    --source "$CAMERA_SOURCE" \
    "$@"
