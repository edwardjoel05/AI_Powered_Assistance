#!/usr/bin/env bash

set -euo pipefail

WORKSPACE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${YOLO_JETSON_IMAGE:-ultralytics/ultralytics:latest-jetson-jetpack4}"
PULL_ONLY=0

ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --pull-only)
      PULL_ONLY=1
      shift
      ;;
    *)
      ARGS+=("$1")
      shift
      ;;
  esac
done

mkdir -p "$WORKSPACE_DIR/models"

echo "Pulling YOLO Jetson image if needed: $IMAGE"
sudo docker image inspect "$IMAGE" >/dev/null 2>&1 || sudo docker pull "$IMAGE"

if [[ "$PULL_ONLY" -eq 1 ]]; then
  echo "Image pull complete."
  exit 0
fi

sudo docker run --rm -it \
  --ipc=host \
  --network host \
  --runtime=nvidia \
  -v "$WORKSPACE_DIR:/workspace" \
  "$IMAGE" \
  python3 /workspace/scripts/export_yolo26_tensorrt.py \
    --model yolo26n.pt \
    --half \
    "${ARGS[@]}"
