#!/usr/bin/env bash
# Starts llama.cpp's llama-server with a small vision-language model.
#
#   ./scripts/start_llm_server.sh                      # default model below
#   MODEL=ggml-org/SmolVLM2-2.2B-Instruct-GGUF ./scripts/start_llm_server.sh
#
# The first run downloads the model (needs internet once); after that it's cached
# (~/.cache/llama.cpp) and runs fully offline.
#
# Install llama-server:
#   Mac:    brew install llama.cpp
#   Jetson: git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
#           cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87
#           cmake --build build --config Release -j 6 --target llama-server
#           (then put build/bin on PATH or set LLAMA_SERVER=/path/to/llama-server)
#
# Candidates to compare with `python -m apa_local bench` (all 4-bit, with vision):
#   ggml-org/SmolVLM2-2.2B-Instruct-GGUF   smallest/fastest, weakest answers
#   ggml-org/Qwen2.5-VL-3B-Instruct-GGUF    middle
#   ggml-org/gemma-3-4b-it-GGUF              best quality of these, ~3.5 GB with vision
# Gemma 3n E2B (mentioned in the meeting) may run text-only in llama.cpp; check
# before relying on it for images.
set -euo pipefail
MODEL="${MODEL:-ggml-org/gemma-3-4b-it-GGUF}"
CTX="${CTX:-4096}"          # keep equal to llm.context_tokens in config.yaml
PORT="${PORT:-8080}"
BIN="${LLAMA_SERVER:-llama-server}"
exec "$BIN" -hf "$MODEL" \
  -c "$CTX" \
  -ngl 99 \
  -np 1 \
  --port "$PORT" --host 127.0.0.1
