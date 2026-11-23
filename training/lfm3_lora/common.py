"""Shared paths and the exact view/prompt the vest gives LFM3, so training matches the vest."""
from __future__ import annotations

import os
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = Path(os.environ.get("APA_LORA_DATA", HERE / "data")).expanduser()

# What the vest's bridge sends the model (board local_assistant/config.jetson.yaml):
# the camera frame shrunk to 640 wide, JPEG quality 75.
VEST_WIDTH = 640
VEST_JPEG_QUALITY = 75

# Where the vest's 1280x720 camera mode (mode 4) sits inside the full 1640x1232 sensor
# image, as fractions: left, top, width, height (measured Nov 20, Claude outputs/
# vest-test-2026-11-20/crop-check). "full" uses the whole sensor.
VIEWS = {
    "mode4": (0.1098, 0.2078, 0.7805, 0.5844),
    "full": (0.0, 0.0, 1.0, 1.0),
}
DEFAULT_VIEW = os.environ.get("APA_LORA_VIEW", "full")  # vest switched to full sensor Nov 23


def vest_view(image, view: str = DEFAULT_VIEW):
    """PIL image of what the model sees on the vest: the camera mode's crop, 640 wide."""
    left, top, w, h = VIEWS[view]
    W, H = image.size
    box = (round(left * W), round(top * H), round((left + w) * W), round((top + h) * H))
    crop = image.crop(box)
    cw, ch = crop.size
    return crop.convert("RGB").resize((VEST_WIDTH, max(1, round(ch * VEST_WIDTH / cw))))


def _board_prompt_module():
    path = str(REPO / "local_assistant")
    if path not in sys.path:
        sys.path.insert(0, path)
    from apa_local import prompt  # the board's own copy (this branch = vest board code)

    return prompt


def random_time(rng: random.Random) -> datetime:
    """A plausible time of use; the vest puts the current time in its system prompt."""
    day = datetime(2026, 11, 2) + timedelta(days=rng.randrange(14))
    return day.replace(hour=rng.randrange(8, 22), minute=rng.randrange(60))


def chat_example(question: str, answer: str | None, image_path: str, seed: str) -> dict:
    """One training row in the vest's message layout: system prompt, a photo message,
    then the question as its own message; the answer is the completion.

    Built with the board's build_messages, so the system prompt and photo caption are
    exactly what the vest sends (no profile, no history, no detector line)."""
    prompt = _board_prompt_module()
    rng = random.Random(seed)
    messages, _ = prompt.build_messages(question, "x", None, [], prompt.PromptBudget(),
                                        now=random_time(rng), detections="")
    out = []
    for m in messages:
        content = m["content"]
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        else:
            content = [{"type": "image"} if c["type"] == "image_url" else c for c in content]
        out.append({"role": m["role"], "content": content})
    row = {"images": [image_path], "prompt": out}
    if answer is not None:
        row["completion"] = [{"role": "assistant", "content": [{"type": "text", "text": answer}]}]
    return row


def openai_messages(question: str, image_b64: str, seed: str) -> list[dict]:
    """The same request as the vest sends llama-server, for evaluating GGUF models."""
    prompt = _board_prompt_module()
    messages, _ = prompt.build_messages(question, image_b64, None, [], prompt.PromptBudget(),
                                        now=random_time(random.Random(seed)), detections="")
    return messages


def read_jsonl(path: Path) -> list[dict]:
    import json

    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except ValueError as exc:
                    raise ValueError(f"{path}:{i}: not valid JSON ({exc})") from exc
    return rows
