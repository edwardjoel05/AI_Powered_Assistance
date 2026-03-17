#!/usr/bin/env bash

set -euo pipefail

JETSON_INFERENCE_DIR="${1:-$HOME/jetson-inference}"

echo "Installing prerequisites..."
sudo apt-get update
sudo apt-get install -y git cmake libpython3-dev python3-numpy python3-pip v4l-utils

if [[ ! -d "$JETSON_INFERENCE_DIR/.git" ]]; then
  echo "Cloning jetson-inference into $JETSON_INFERENCE_DIR"
  git clone --recursive --depth=1 https://github.com/dusty-nv/jetson-inference "$JETSON_INFERENCE_DIR"
else
  echo "jetson-inference already exists at $JETSON_INFERENCE_DIR"
  echo "Updating submodules..."
  git -C "$JETSON_INFERENCE_DIR" submodule update --init --recursive
fi

mkdir -p "$JETSON_INFERENCE_DIR/build"
cd "$JETSON_INFERENCE_DIR/build"

echo
echo "Starting CMake. If prompted to download pretrained models, answer Yes."
cmake ../

echo
echo "Building jetson-inference. This may take a while on Nano..."
make -j"$(nproc)"

echo
echo "Installing system-wide..."
sudo make install
sudo ldconfig

echo
echo "Verifying Python modules..."
python3 -c "import jetson.inference, jetson.utils; print('jetson-inference install verified')"

echo
echo "Done."
