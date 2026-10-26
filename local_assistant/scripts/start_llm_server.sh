#!/usr/bin/env bash
# Starts llama.cpp's llama-server with a small vision-language model.
#
#   ./scripts/start_llm_server.sh                      # default model below
#   MODEL=ggml-org/SmolVLM2-2.2B-Instruct-GGUF ./scripts/start_llm_server.sh
#
# Model files: if the two .gguf files are already in MODEL_DIR (default ~/models), they
# are used directly. Otherwise llama-server downloads MODEL from Hugging Face (needs
# internet once and a build with HTTPS support; Homebrew's has it). After that everything
# runs offline.
#
# Install llama-server:
#   Mac:    brew install llama.cpp
#   Jetson (tested on Orin Nano Super, JetPack 6.2, Oct 25 2026; ~45 min to build):
#     echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc && export PATH=/usr/local/cuda/bin:$PATH
#     git clone --depth 1 https://github.com/ggml-org/llama.cpp ~/llama.cpp && cd ~/llama.cpp
#     cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 \
#           -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
#     cmake --build build --config Release -j 4 --target llama-server
#   That build can't download over HTTPS, so fetch the model files with curl:
#     mkdir -p ~/models && cd ~/models
#     curl -L -C - -O https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF/resolve/main/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf
#     curl -L -C - -O https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF/resolve/main/mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf
#
# Models compared with `python -m apa_local bench` (Oct 25 2026, see RESULTS.md):
#   ggml-org/Qwen2.5-VL-3B-Instruct-GGUF    default: most accurate, nothing invented;
#                                            first sentence ~2.6 s on an M2 Mac, ~1.9 s on the Jetson
#   ggml-org/SmolVLM2-2.2B-Instruct-GGUF   ~2.6 s on the Mac, one-word answers, invented a door
#   ggml-org/gemma-3-4b-it-GGUF             ~6.6 s on the Mac, invented a door and a blue wall
set -euo pipefail
MODEL="${MODEL:-ggml-org/Qwen2.5-VL-3B-Instruct-GGUF}"
MODEL_DIR="${MODEL_DIR:-$HOME/models}"
CTX="${CTX:-4096}"          # keep equal to llm.context_tokens in config.yaml
PORT="${PORT:-8080}"

# llama-server: $LLAMA_SERVER, then PATH, then a source build in ~/llama.cpp.
BIN="${LLAMA_SERVER:-}"
if [ -z "$BIN" ]; then
  if command -v llama-server >/dev/null 2>&1; then
    BIN=llama-server
  elif [ -x "$HOME/llama.cpp/build/bin/llama-server" ]; then
    BIN="$HOME/llama.cpp/build/bin/llama-server"
  else
    echo "llama-server not found. Install it (see the top of this script)." >&2
    exit 1
  fi
fi

# Local files for this model? e.g. ggml-org/Qwen2.5-VL-3B-Instruct-GGUF ->
#   Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf and mmproj-Qwen2.5-VL-3B-Instruct-*.gguf
NAME="$(basename "$MODEL")"; NAME="${NAME%-GGUF}"
WEIGHTS="$(ls "$MODEL_DIR/$NAME"-Q4_K_M.gguf 2>/dev/null | head -1 || true)"
MMPROJ="$(ls "$MODEL_DIR/mmproj-$NAME"-*.gguf 2>/dev/null | head -1 || true)"

COMMON=(-c "$CTX" -ngl 99 -np 1 --port "$PORT" --host 127.0.0.1)
if [ -n "$WEIGHTS" ] && [ -n "$MMPROJ" ]; then
  echo "Using local files: $WEIGHTS + $MMPROJ"
  exec "$BIN" -m "$WEIGHTS" --mmproj "$MMPROJ" "${COMMON[@]}"
fi
exec "$BIN" -hf "$MODEL" "${COMMON[@]}"
