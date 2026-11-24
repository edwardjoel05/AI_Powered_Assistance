#!/usr/bin/env bash
# One-time setup of the LoRA training environment on a Villanova GPU server
# (ecegpu01 / cperesearch0; reachable on the campus network or VPN).
#
#   scp -r training/lfm3_lora ecegpu01.villanova.edu:apa-lora-kit
#   ssh ecegpu01.villanova.edu 'bash apa-lora-kit/setup_server.sh'
#
# Everything goes in $LORA_HOME (default ~/apa-lora): venv, Hugging Face cache, llama.cpp
# (for its LoRA->GGUF converter only), data and runs. Set LORA_HOME to a scratch disk if
# the home quota is small (the model is ~5 GB in bf16, plus checkpoints).
set -euo pipefail
LORA_HOME="${LORA_HOME:-$HOME/apa-lora}"
MODEL_ID="${MODEL_ID:-LiquidAI/LFM3-VL-2B}"
here="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$LORA_HOME"
export HF_HOME="$LORA_HOME/hf"

echo "== machine"
hostname; nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv || {
  echo "nvidia-smi failed: no GPU visible" >&2; exit 1; }
df -h "$LORA_HOME" | tail -1
quota -s 2>/dev/null | tail -3 || true
cuda_major=$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9]*\)\.\([0-9]*\).*/\1\2/p' | head -1)
echo "driver supports CUDA ${cuda_major:-?}"

echo "== python environment"
if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
UV="$(command -v uv || echo "$HOME/.local/bin/uv")"
[ -d "$LORA_HOME/venv" ] || "$UV" venv --python 3.11 "$LORA_HOME/venv"
# shellcheck disable=SC1091
source "$LORA_HOME/venv/bin/activate"
# PyTorch wheel matching the driver: cu128 needs a 12.8+ driver, else cu126, else cu124.
if [ "${cuda_major:-0}" -ge 128 ]; then idx=cu128; elif [ "${cuda_major:-0}" -ge 126 ]; then idx=cu126; else idx=cu124; fi
"$UV" pip install torch torchvision --index-url "https://download.pytorch.org/whl/$idx"
# No -U: it would replace the matched torch with PyPI's latest and break torchvision.
"$UV" pip install transformers peft accelerate pillow huggingface_hub safetensors sentencepiece numpy

echo "== llama.cpp (converter only)"
if [ ! -d "$LORA_HOME/llama.cpp" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LORA_HOME/llama.cpp"
fi
"$UV" pip install -e "$LORA_HOME/llama.cpp/gguf-py" protobuf

echo "== model download + load test"
cp -r "$here"/*.py "$here"/*.sh "$LORA_HOME/" 2>/dev/null || true
python - "$MODEL_ID" <<'EOF'
import sys, time, torch, transformers, peft
from transformers import AutoModelForImageTextToText, AutoProcessor
from PIL import Image
mid = sys.argv[1]
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "| transformers", transformers.__version__, "| peft", peft.__version__)
t = time.time()
rev = "23387beda43c60310348e83e25f78f33c3140d3a" if mid == "LiquidAI/LFM3-VL-2B" else None  # reviewed custom code
proc = AutoProcessor.from_pretrained(mid, revision=rev, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(mid, revision=rev, trust_remote_code=True,
                                                    dtype=torch.bfloat16, device_map="cuda")
print(f"loaded in {time.time()-t:.0f}s; {sum(p.numel() for p in model.parameters())/1e9:.2f}B params; "
      f"GPU memory {torch.cuda.memory_allocated()/1e9:.1f} GB")
img = Image.new("RGB", (640, 360), (120, 160, 200))
msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What colour is this?"}]}]
text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
inp = proc(text=[text], images=[[img]], return_tensors="pt").to("cuda")
print("image+prompt tokens:", inp["input_ids"].shape[1])
out = model.generate(**inp, max_new_tokens=20, do_sample=False)
print("answer:", proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0])
import torch.nn as nn, re
frozen = re.compile(r"vision|visual|image|projector|multi_modal|mm_|lm_head|embed", re.I)
kinds = sorted({n.rsplit(".",1)[-1] for n, m in model.named_modules() if isinstance(m, nn.Linear) and not frozen.search(n)})
print("language-model Linear layer kinds (LoRA targets):", kinds)
EOF
echo "== done. Activate with: source $LORA_HOME/venv/bin/activate && export HF_HOME=$HF_HOME"
