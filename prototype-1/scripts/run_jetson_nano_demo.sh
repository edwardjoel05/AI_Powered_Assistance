#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python3 "$SCRIPT_DIR/jetson_nano_detectnet_demo.py" \
  --input /dev/video0 \
  --output display://0 \
  --network ssd-mobilenet-v2 \
  --threshold 0.50 \
  --overlay box,labels,conf \
  "$@"
