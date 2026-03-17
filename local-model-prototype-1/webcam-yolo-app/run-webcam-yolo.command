#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

pause_on_error() {
  echo
  read -r -p "Press Enter to close this window..." _
}

if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3.9 or newer was not found."
  echo "Install Python, then double-click this file again."
  pause_on_error
  exit 1
fi

if [ ! -d ".venv" ]; then
  echo "Creating local virtual environment..."
  python3 -m venv .venv
fi

VENV_PYTHON=".venv/bin/python"
SETUP_MARKER=".venv/.setup-complete"

if [ ! -f "$SETUP_MARKER" ] || [ "requirements.txt" -nt "$SETUP_MARKER" ]; then
  echo "Installing app dependencies..."
  "$VENV_PYTHON" -m pip install --upgrade pip
  "$VENV_PYTHON" -m pip install -r requirements.txt
  touch "$SETUP_MARKER"
fi

if ! "$VENV_PYTHON" launcher.py; then
  echo
  echo "The app failed to launch."
  pause_on_error
  exit 1
fi
