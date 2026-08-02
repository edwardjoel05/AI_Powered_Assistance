#!/usr/bin/env bash
# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance
# Install offline TTS dependencies for V0.2 (Mac / Jetson).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
V02_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${V02_ROOT}/.." && pwd)"

echo "=== V0.2 TTS setup ==="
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
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt

# Full pipeline needs V0.1 detection stack
if [[ -f "${REPO_ROOT}/V0.1/requirements-jetson.txt" ]]; then
  echo "Installing V0.1 detection deps for main.py..."
  pip install -r "${REPO_ROOT}/V0.1/requirements-jetson.txt" || true
fi

echo ""
echo "Setup complete."
echo "  Unit tests:  source .venv/bin/activate && pytest tests/ -q"
echo "  Mac smoke:   python src/main.py --source ../V0.1/tests/fixtures/bus.jpg --no-display --tts-backend log --max-frames 10"
echo "  Jetson live: python src/main.py --source 0"
echo "  Headless:    python src/main.py --source 0 --no-display"
