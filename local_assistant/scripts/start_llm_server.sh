#!/usr/bin/env bash
# Starts llama.cpp's llama-server with a vision-language model.
#
#   ./scripts/start_llm_server.sh                       # default model: qwen3.5-2b
#   MODEL=qwen2.5-vl-3b ./scripts/start_llm_server.sh   # the model tested on Oct 25
#
# Models are presets (see scripts/models.sh). Download one first:
#   ./scripts/download_llm.sh qwen3.5-2b
# Files go to <project>/models/<name>/ (or ~/models/<name>/ on the Jetson) and everything
# runs offline after that.
#
# Install llama-server:
#   Mac:    brew install llama.cpp
#   Jetson (tested on Orin Nano Super, JetPack 6.2, Oct 25 2026; ~45 min to build):
#     echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc && export PATH=/usr/local/cuda/bin:$PATH
#     git clone --depth 1 https://github.com/ggml-org/llama.cpp ~/llama.cpp && cd ~/llama.cpp
#     cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 \
#           -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
#     cmake --build build --config Release -j 4 --target llama-server
#
# Models compared so far (see docs/RESULTS.md): qwen2.5-vl-3b beat SmolVLM2 and Gemma 3 4B on the
# Mac; first sentence ~0.6 s on the Jetson with the photo read early. qwen3.5-2b scores
# higher on Qwen's published benchmarks and is ~0.65 GB smaller; test it with bench/replay.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=models.sh
source "$here/models.sh"

MODEL="${MODEL:-$DEFAULT_MODEL}"
# Models live in the project's own models/ folder (AI_Powered_Assistance/models) when it
# exists, as on Ted's Mac; otherwise ~/models (the Jetson). MODEL_DIR overrides both.
repo_root="$(cd "$here/../.." && pwd)"
if [ -z "${MODEL_DIR:-}" ]; then
  if [ -d "$repo_root/models" ]; then MODEL_DIR="$repo_root/models"; else MODEL_DIR="$HOME/models"; fi
fi
CTX="${CTX:-4096}"          # keep equal to llm.context_tokens in config.yaml
PORT="${PORT:-8080}"

# llama-server: $LLAMA_SERVER, then PATH, then a source build in the project's
# llama.cpp-src/ folder, then ~/llama.cpp (the Jetson).
BIN="${LLAMA_SERVER:-}"
if [ -z "$BIN" ]; then
  if command -v llama-server >/dev/null 2>&1; then
    BIN=llama-server
  elif [ -x "$repo_root/llama.cpp-src/build/bin/llama-server" ]; then
    BIN="$repo_root/llama.cpp-src/build/bin/llama-server"
  elif [ -x "$HOME/llama.cpp/build/bin/llama-server" ]; then
    BIN="$HOME/llama.cpp/build/bin/llama-server"
  else
    echo "llama-server not found. Install it (see the top of this script)." >&2
    exit 1
  fi
fi

COMMON=(-c "$CTX" -ngl 99 -np 1 --port "$PORT" --host 127.0.0.1
        --threads "${THREADS:-2}" --threads-batch "${THREADS_BATCH:-2}"
        --batch-size "${BATCH:-128}" --ubatch-size "${UBATCH:-128}"
        --log-verbosity "${LLAMA_LOG_VERBOSITY:-3}")
# Newer llama-server keeps old prompts in a RAM cache of up to 8 GB by default. On the
# 8 GB Jetson that cache grew with every new photo until the board ran out of memory and
# froze (Oct 26, after ~80 test questions). We don't use it: reading the photo early reuses
# the slot's own memory, not this cache. Off unless CACHE_RAM_MB is set.
if "$BIN" --help 2>&1 | grep -q -- "--cache-ram"; then
  COMMON+=(--cache-ram "${CACHE_RAM_MB:-0}")
fi

# Optional LoRA adapter (e.g. the campus fine-tune), loaded next to the unchanged model:
#   LORA=/home/aditano/models/lfm3-campus-r16.gguf   (systemd drop-in on the vest)
# Unset = the plain model, exactly as before. Undo = remove LORA.
if [ -n "${LORA:-}" ]; then
  if [ -f "$LORA" ]; then
    COMMON+=(--lora "$LORA")
    echo "LoRA adapter: $LORA"
  else
    echo "LORA=$LORA not found; starting without it" >&2
  fi
fi

# Older usage: MODEL=ggml-org/SomeModel-GGUF downloads straight from Hugging Face.
if [[ "$MODEL" == */* ]]; then
  exec "$BIN" -hf "$MODEL" "${COMMON[@]}"
fi

if ! model_preset "$MODEL"; then
  echo "Unknown model '$MODEL'. Choose one of: $(model_names)" >&2
  exit 1
fi
find_local_files "$MODEL" "$MODEL_DIR"
# Fallback: model kept inside the repo (local_assistant/models/, gitignored)
if [ -z "$WEIGHTS" ]; then find_local_files "$MODEL" "$here/../models"; fi
if [ -n "$WEIGHTS" ] && [ -n "$MMPROJ" ]; then
  echo "Model: $MODEL  ($WEIGHTS + $MMPROJ)"
  # ${arr[@]+...} keeps macOS bash 3.2 happy when the flags list is empty (set -u)
  exec "$BIN" -m "$WEIGHTS" --mmproj "$MMPROJ" ${MODEL_FLAGS[@]+"${MODEL_FLAGS[@]}"} "${COMMON[@]}"
fi
if [ "$MODEL" = "qwen2.5-vl-3b" ]; then
  # Homebrew's llama-server can download this one itself (as on the Mac on Oct 25).
  exec "$BIN" -hf "$MODEL_REPO" "${COMMON[@]}"
fi
echo "Model '$MODEL' isn't downloaded yet. Run:  ./scripts/download_llm.sh $MODEL" >&2
exit 1
