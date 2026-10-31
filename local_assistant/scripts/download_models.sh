#!/usr/bin/env bash
# Downloads the offline speech-to-text model (Whisper, ONNX) from the sherpa-onnx
# GitHub releases into local_assistant/models/.
#   ./scripts/download_models.sh            # base.en (default, ~150 MB)
#   ./scripts/download_models.sh tiny.en    # ~2x faster, mishears more
#   ./scripts/download_models.sh voice      # the neural voice (tts.voice in config.yaml), ~80 MB
#   ./scripts/download_models.sh voice vits-piper-en_US-amy-medium   # another Piper voice
# The voice also needs espeak-ng (brew install espeak-ng / apt install espeak-ng).
# The LLM: ./scripts/download_llm.sh. The Jetson has no internet: download on a Mac and copy
# models/ over (rsync -a models/ ted@192.168.55.1:AI_Powered_Assistance/local_assistant/models/).
set -euo pipefail
SIZE="${1:-base.en}"
cd "$(dirname "$0")/.."
mkdir -p models
if [ "$SIZE" = "voice" ]; then
  VOICE="${2:-vits-piper-en_US-ryan-medium}"
  if [ -d "models/tts/${VOICE}" ]; then echo "models/tts/${VOICE} already present"; exit 0; fi
  mkdir -p models/tts
  URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/${VOICE}.tar.bz2"
  echo "Downloading ${URL}"
  curl -fL --retry 3 -o "models/tts/${VOICE}.tar.bz2" "${URL}"
  tar -xjf "models/tts/${VOICE}.tar.bz2" -C models/tts
  rm "models/tts/${VOICE}.tar.bz2"
  echo "Done: models/tts/${VOICE}"
  exit 0
fi
NAME="sherpa-onnx-whisper-${SIZE}"
if [ -d "models/${NAME}" ]; then echo "models/${NAME} already present"; exit 0; fi
URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/${NAME}.tar.bz2"
echo "Downloading ${URL}"
curl -fL --retry 3 -o "models/${NAME}.tar.bz2" "${URL}"
tar -xjf "models/${NAME}.tar.bz2" -C models
rm "models/${NAME}.tar.bz2"
# Keep only the int8 weights; the float versions are 3-4x larger and not used.
find "models/${NAME}" \( -name "*-encoder.onnx" -o -name "*-decoder.onnx" \) | while read -r f; do
  int8="${f%.onnx}.int8.onnx"; [ -f "$int8" ] && rm "$f"
done
echo "Done: models/${NAME}"
