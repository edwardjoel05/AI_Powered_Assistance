#!/usr/bin/env bash
# Turn a trained adapter into a file llama.cpp (the vest) can load.
#
#   bash export_gguf.sh runs/r16/adapter            # -> runs/r16/lfm3-campus-lora.gguf
#
# llama-server then loads it next to the unchanged model with:  --lora lfm3-campus-lora.gguf
# (undo = drop the flag). If the converter refuses LFM3, MERGE=1 merges the adapter into
# the model and makes a full Q4_K_M GGUF instead (needs llama-quantize built).
set -euo pipefail
LORA_HOME="${LORA_HOME:-$HOME/apa-lora}"
MODEL_ID="${MODEL_ID:-LiquidAI/LFM3-VL-2B}"
# Reviewed revision of the repo's custom code (same as train_lora.py).
MODEL_REVISION="${MODEL_REVISION:-23387beda43c60310348e83e25f78f33c3140d3a}"
export HF_HOME="${HF_HOME:-$LORA_HOME/hf}"
adapter="$(cd "$1" && pwd)"
run="$(dirname "$adapter")"
LCPP="$LORA_HOME/llama.cpp"
base="$(python -c "from huggingface_hub import snapshot_download as s; print(s('$MODEL_ID', revision='$MODEL_REVISION'))")"

if [ "${MERGE:-0}" != 1 ]; then
  python "$LCPP/convert_lora_to_gguf.py" "$adapter" --base "$base" \
    --outfile "$run/lfm3-campus-lora.gguf" --outtype f16
  ls -lh "$run/lfm3-campus-lora.gguf"
  exit 0
fi

python - "$MODEL_ID" "$MODEL_REVISION" "$adapter" "$run/merged" <<'EOF'
import sys, torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor
mid, rev, adapter, out = sys.argv[1:]
model = AutoModelForImageTextToText.from_pretrained(mid, revision=rev, trust_remote_code=True, dtype=torch.bfloat16)
model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
model.save_pretrained(out)
AutoProcessor.from_pretrained(mid, revision=rev, trust_remote_code=True).save_pretrained(out)
print("merged into", out)
EOF
python "$LCPP/convert_hf_to_gguf.py" "$run/merged" --outfile "$run/lfm3-campus-f16.gguf" --outtype f16
if [ ! -x "$LCPP/build/bin/llama-quantize" ]; then
  cmake -S "$LCPP" -B "$LCPP/build" -DGGML_CUDA=OFF >/dev/null && cmake --build "$LCPP/build" --target llama-quantize -j 8
fi
"$LCPP/build/bin/llama-quantize" "$run/lfm3-campus-f16.gguf" "$run/LFM3-VL-2B-campus-Q4_K_M.gguf" Q4_K_M
ls -lh "$run"/*.gguf
