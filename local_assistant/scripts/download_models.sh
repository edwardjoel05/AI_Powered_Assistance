#!/usr/bin/env bash
# Downloads the offline speech-to-text model (Whisper, ONNX) from the sherpa-onnx
# GitHub releases into local_assistant/models/.
#   ./scripts/download_models.sh            # base.en (default, ~150 MB)
#   ./scripts/download_models.sh tiny.en    # ~2x faster, mishears more
# The LLM is downloaded by llama-server itself; see start_llm_server.sh.
set -euo pipefail
SIZE="${1:-base.en}"
cd "$(dirname "$0")/.."
mkdir -p models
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
