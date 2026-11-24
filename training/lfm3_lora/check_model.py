"""Load LFM3-VL-2B on the GPU, answer one question, list the LoRA target layers.

  python check_model.py [LiquidAI/LFM3-VL-2B]
"""
import sys, time, torch, transformers, peft
from transformers import AutoModelForImageTextToText, AutoProcessor
from PIL import Image
mid = sys.argv[1] if len(sys.argv) > 1 else "LiquidAI/LFM3-VL-2B"
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "| transformers", transformers.__version__, "| peft", peft.__version__)
t = time.time()
proc = AutoProcessor.from_pretrained(mid)
model = AutoModelForImageTextToText.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda")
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
