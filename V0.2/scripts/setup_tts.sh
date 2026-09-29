#!/usr/bin/env bash
# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance
# Create the standalone V0.2 environment and install runtime dependencies.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
V02_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "=== V0.2 standalone setup ==="
echo "V0.2 root: ${V02_ROOT}"

if [[ "$(uname -s)" == "Linux" ]]; then
  if command -v apt-get >/dev/null 2>&1; then
    echo "Installing espeak-ng (pyttsx3 backend on Jetson/Linux)..."
    sudo apt-get update -qq
    sudo apt-get install -y espeak-ng espeak-ng-data libespeak-ng1 || true
  else
    echo "Note: apt-get not found; install espeak-ng manually if using pyttsx3."
  fi
elif [[ "$(uname -s)" == "Darwin" ]]; then
  echo "macOS: pyttsx3 uses system NSSpeechSynthesizer (no apt package needed)."
fi

cd "${V02_ROOT}"
if [[ ! -d .venv ]]; then
  # Inherit JetPack's system OpenCV/GStreamer bindings.
  python3 -m venv --system-site-packages .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

python -m pip install --upgrade pip

if ! python -c 'import torch; assert torch.cuda.is_available()' >/dev/null 2>&1; then
  echo "ERROR: CUDA-enabled NVIDIA PyTorch is not installed in V0.2/.venv."
  echo "Install the JetPack-compatible NVIDIA wheel, then rerun this script."
  exit 1
fi

python -m pip install -r requirements.txt

echo ""
echo "Setup complete."
echo "  Unit tests:  source .venv/bin/activate && pytest tests/ -q"
echo "  Smoke:       python src/main.py --source tests/fixtures/bus.jpg --no-display --tts-backend log --max-frames 10"
echo "  Jetson live: python src/main.py --source csi0 --device cuda"
echo "  Headless:    python src/main.py --source csi0 --device cuda --no-display"
