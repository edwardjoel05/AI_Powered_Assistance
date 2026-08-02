#!/usr/bin/env bash
# harness-round-12
# Jetson Orin Nano setup for V0.1 object detection pipeline.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
V0_1_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "=== AI Powered Assistance V0.1 — Jetson Setup ==="
echo "Project root: ${V0_1_ROOT}"

if [[ ! -f /etc/nv_tegra_release ]]; then
  echo "Warning: this does not appear to be a Jetson device."
  echo "Continue only for dependency checks on a dev machine."
fi

echo
echo "Installing system packages..."
sudo apt-get update
sudo apt-get install -y \
  python3-pip \
  python3-venv \
  v4l-utils \
  libopencv-dev \
  python3-opencv

echo
echo "Checking USB camera..."
if command -v v4l2-ctl >/dev/null 2>&1; then
  v4l2-ctl --list-devices || true
else
  echo "v4l2-ctl not available."
fi

echo
echo "Creating Python virtual environment..."
python3 -m venv "${V0_1_ROOT}/.venv"
source "${V0_1_ROOT}/.venv/bin/activate"
pip install --upgrade pip
pip install -r "${V0_1_ROOT}/requirements-jetson.txt"

echo
echo "Setting Jetson performance mode (optional, for demos)..."
if command -v nvpmodel >/dev/null 2>&1; then
  sudo nvpmodel -m 0 || true
fi
if command -v jetson_clocks >/dev/null 2>&1; then
  sudo jetson_clocks || true
fi

echo
echo "Setup complete."
echo "Next steps:"
echo "  1. source ${V0_1_ROOT}/.venv/bin/activate"
echo "  2. ${V0_1_ROOT}/scripts/export_model.sh"
echo "  3. python ${V0_1_ROOT}/src/main.py"