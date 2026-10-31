#!/usr/bin/env bash
# Downloads an AI model (language model + image encoder) into ~/models/<name>/ with curl,
# so it works on the Jetson too (its llama.cpp build can't download by itself).
#
#   ./scripts/download_llm.sh                 # default model (lfm3-vl-2b)
#   ./scripts/download_llm.sh qwen3-vl-4b     # another preset, see scripts/models.sh
#
# The file names are looked up from Hugging Face's file list, so the right 4-bit (Q4_K_M)
# model file and image encoder are picked even if a repo names them differently.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=models.sh
source "$here/models.sh"

NAME="${1:-$DEFAULT_MODEL}"
MODEL_DIR="${MODEL_DIR:-$HOME/models}"
HF="${HF_ENDPOINT:-https://huggingface.co}"
if ! model_preset "$NAME"; then
  echo "Unknown model '$NAME'. Choose one of: $(model_names)" >&2
  exit 1
fi

echo "Looking up files in $MODEL_REPO ..."
listing="$(curl -fsSL "$HF/api/models/$MODEL_REPO/tree/main")" || {
  echo "Couldn't reach Hugging Face. Check the internet connection." >&2; exit 1; }
names="$(printf '%s' "$listing" | python3 -c 'import json,sys; [print(f["path"]) for f in json.load(sys.stdin) if f.get("type")=="file"]')"
{ read -r weights; read -r mmproj; } < <(printf '%s\n' "$names" | pick_files)
if [ -z "$weights" ] || [ -z "$mmproj" ]; then
  echo "Couldn't find a Q4_K_M model file and an mmproj image encoder in $MODEL_REPO." >&2
  echo "Files there:" >&2; printf '%s\n' "$names" >&2
  exit 1
fi

dest="$MODEL_DIR/$NAME"
mkdir -p "$dest"
for f in "$weights" "$mmproj"; do
  echo "Downloading $f"
  # -C - resumes a partial download if the connection drops
  curl -fL --retry 3 -C - -o "$dest/$f" "$HF/$MODEL_REPO/resolve/main/$f"
done
echo
ls -lh "$dest"
echo "Done. Start it with: MODEL=$NAME ./scripts/start_llm_server.sh"
