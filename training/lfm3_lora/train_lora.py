"""LoRA-tune LFM3-VL-2B on the campus answers (GPU server).

  python train_lora.py --data ~/apa-lora/data --out ~/apa-lora/runs/r16    # full run
  python train_lora.py ... --max-steps 20                                 # smoke test
  python train_lora.py --data data --dry-run                              # no model: show one example

One GPU is plenty for a 2B model (pick it with CUDA_VISIBLE_DEVICES=0). With 4 GPUs, run
different settings side by side instead, e.g. --rank 8 / --rank 16 / --lr 5e-5, each on
its own GPU and --out folder, then compare them with eval_gguf.py.

Only the language model gets LoRA layers; the vision encoder and projector stay frozen,
so the vest keeps its mmproj file and only a small adapter is added. The loss covers the
answer only (the system prompt, photo and question are masked), with images resized
exactly as the vest sends them (views/ are already the vest's 640-wide view).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

MODEL_ID = "LiquidAI/LFM3-VL-2B"
# The repo's model and processor are custom code (trust_remote_code); this is the reviewed revision.
MODEL_REVISION = "23387beda43c60310348e83e25f78f33c3140d3a"
FROZEN_PARTS = re.compile(r"vision|visual|image|projector|multi_modal|mm_|lm_head|embed", re.I)


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def language_lora_targets(model) -> list[str]:
    """Full names of every Linear layer in the language model (not vision/projector)."""
    import torch.nn as nn

    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and not FROZEN_PARTS.search(n)]
    if not names:
        raise SystemExit("found no language-model Linear layers; check the model's module names")
    return names


class Collator:
    """Tokenises prompt+answer with the image and masks everything but the answer."""

    def __init__(self, processor, data_dir: Path, max_length: int) -> None:
        self.processor = processor
        self.data_dir = data_dir
        self.max_length = max_length
        processor.tokenizer.padding_side = "right"

    def __call__(self, rows: list[dict]):
        import torch
        from PIL import Image

        full_texts, prompt_texts, images = [], [], []
        for r in rows:
            img = Image.open(self.data_dir / r["images"][0]).convert("RGB")
            images.append([img])
            prompt_texts.append(self.processor.apply_chat_template(
                r["prompt"], tokenize=False, add_generation_prompt=True))
            full_texts.append(self.processor.apply_chat_template(
                r["prompt"] + r["completion"], tokenize=False))
        batch = self.processor(text=full_texts, images=images, return_tensors="pt", padding=True)
        prompts = self.processor(text=prompt_texts, images=images, return_tensors="pt", padding=True)
        labels = batch["input_ids"].clone()
        pad_id = self.processor.tokenizer.pad_token_id
        for i in range(len(rows)):
            n_prompt = int(prompts["attention_mask"][i].sum())
            labels[i, :n_prompt] = -100
        labels[batch["attention_mask"] == 0] = -100
        if pad_id is not None:
            labels[batch["input_ids"] == pad_id] = -100
        if batch["input_ids"].shape[1] > self.max_length:
            raise ValueError(f"example longer than {self.max_length} tokens; raise --max-length")
        batch["labels"] = labels
        if not torch.any(labels != -100):
            raise ValueError("an entire batch was masked; the chat template split is wrong")
        return batch


def check_masking(collator: Collator, row: dict) -> None:
    """Print what the loss is computed on, to see that it is exactly the answer."""
    batch = collator([row])
    ids = batch["input_ids"][0][batch["labels"][0] != -100]
    print("loss is computed on:", repr(collator.processor.tokenizer.decode(ids)))
    print("expected answer:   ", repr(row["completion"][0]["content"][0]["text"]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, required=True, help="folder with sft/ and views/")
    ap.add_argument("--out", type=Path, default=Path("runs/lora"))
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--revision", default=MODEL_REVISION,
                    help="model repo commit; the repo runs custom code, so keep it pinned")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--eval-steps", type=int, default=20,
                    help="check validation loss this often (optimizer steps)")
    ap.add_argument("--patience", type=int, default=3,
                    help="stop after this many checks without a better validation loss")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--workers", type=int, default=0 if sys.platform == "win32" else 2,
                    help="data loader worker processes (0 on Windows, where workers are slow to start)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    train = read_jsonl(args.data / "sft" / "train.jsonl")
    val_path = args.data / "sft" / "val.jsonl"
    val = read_jsonl(val_path) if val_path.exists() else []
    print(f"{len(train)} train / {len(val)} validation examples")
    if args.dry_run:
        print(json.dumps(train[0], indent=1, ensure_ascii=False))
        return 0

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForImageTextToText, AutoProcessor, EarlyStoppingCallback, Trainer,
                              TrainingArguments)

    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(args.model, revision=args.revision, trust_remote_code=True,
                                                        dtype=torch.bfloat16, device_map="cuda")
    targets = language_lora_targets(model)
    kinds = sorted({t.rsplit(".", 1)[-1] for t in targets})
    print(f"LoRA on {len(targets)} language-model layers: {kinds}")
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                                             target_modules=targets, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    model.enable_input_require_grads()

    collator = Collator(processor, args.data, args.max_length)
    check_masking(collator, train[0])

    targs = TrainingArguments(
        output_dir=str(args.out), per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch, gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, num_train_epochs=args.epochs, max_steps=args.max_steps,
        # transformers 5 dropped warmup_ratio; a float < 1 in warmup_steps is the same 5% ratio.
        lr_scheduler_type="cosine", warmup_steps=0.05, weight_decay=0.0, bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5, eval_strategy="steps" if val else "no", eval_steps=args.eval_steps,
        save_strategy="steps", save_steps=args.eval_steps,
        save_total_limit=3, load_best_model_at_end=bool(val), metric_for_best_model="eval_loss",
        report_to="none", remove_unused_columns=False, dataloader_num_workers=args.workers, seed=args.seed)
    # Train lightly: keep the checkpoint with the best validation loss and stop once it
    # stops improving, so the model learns the style without forgetting everything else.
    callbacks = [EarlyStoppingCallback(early_stopping_patience=args.patience)] if val else []
    trainer = Trainer(model=model, args=targs, train_dataset=train, eval_dataset=val or None,
                      data_collator=collator, callbacks=callbacks)
    trainer.train()
    final = args.out / "adapter"
    model.save_pretrained(final)
    processor.save_pretrained(final)
    (args.out / "train_args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1))
    print(f"adapter saved to {final}")
    if val:
        print("final eval:", trainer.evaluate())
    return 0


if __name__ == "__main__":
    sys.exit(main())
