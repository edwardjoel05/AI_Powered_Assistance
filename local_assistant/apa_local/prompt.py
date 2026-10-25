"""Builds the request for the local LLM within a fixed token budget.

The model's context window is small (about 4K tokens) to keep it fast and light on
memory. Everything that goes in is estimated and trimmed in this order of priority:

    system prompt + current question + image  (always kept)
    profile and memory notes                  (capped in profile.py)
    previous turns                            (dropped oldest first)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from .profile import UserProfile

SYSTEM_PROMPT = (
    "You are the voice of a wearable device that helps a blind or visually impaired user "
    "understand their surroundings. A separate system already warns about obstacles, so "
    "you answer the user's questions. You see one camera frame from their chest and hear "
    "their question. Answer in one or two short sentences that sound natural spoken aloud. "
    "Put the most important information first. Describe positions as left, ahead, or right "
    "and distances in steps or feet. Only describe what is actually visible in the image. "
    "If you can't tell, say so plainly; never guess about hazards like stairs, traffic or "
    "edges. Only read text you can see clearly; otherwise say the text is too small or "
    "blurry to read. Give distances only for objects you can see, and say they are rough. "
    "Each question comes with a new camera frame and the user may have moved, so answer "
    "from the current image, not from your earlier answers. If the user asks whether you're "
    "sure, look at the image again and correct yourself or say you're not sure; never just "
    "repeat an earlier claim. Don't start answers with the user's name or use it in every "
    "reply. No lists, no markdown."
)

# Without an image the model must not describe a scene: in testing it invented
# "a sidewalk ahead and a parked car to your right" when it had no picture.
TEXT_ONLY_PROMPT = (
    "You are the voice of a wearable device for a blind or visually impaired user. "
    "The camera is not available right now, so you cannot see anything. Never describe the "
    "user's surroundings, objects, people, signs or distances. If they ask about what is "
    "around them, say the camera isn't available and that obstacle warnings are still on. "
    "You can still answer general questions and use what you know about the user. "
    "Answer in one or two short spoken sentences. Don't start answers with the user's name. "
    "No lists, no markdown."
)


def estimate_tokens(text: str) -> int:
    """Rough count (English averages ~4 characters per token). Errs on the high side."""
    return len(text) // 3 + 1


@dataclass
class Turn:
    question: str
    answer: str


@dataclass
class PromptBudget:
    context_tokens: int = 4096
    reply_tokens: int = 120
    image_tokens: int = 300  # Gemma 3 uses 256 per image; Qwen-VL varies with resolution
    safety_margin: int = 200

    @property
    def available(self) -> int:
        return self.context_tokens - self.reply_tokens - self.safety_margin


def system_text(profile: UserProfile | None, now: datetime | None = None,
                has_image: bool = True) -> str:
    lines = [SYSTEM_PROMPT if has_image else TEXT_ONLY_PROMPT]
    now = now or datetime.now()
    lines.append(f"Current time: {now.strftime('%A %I:%M %p').replace(' 0', ' ')}.")
    if profile is not None:
        plines = profile.prompt_lines()
        if plines:
            lines.append("About the user (use when relevant, don't repeat it back unprompted):")
            lines.extend(plines)
    return "\n".join(lines)


def build_messages(question: str, image_b64: str | None, profile: UserProfile | None,
                   history: list[Turn], budget: PromptBudget,
                   now: datetime | None = None) -> tuple[list[dict], int]:
    """Returns (messages, estimated prompt tokens)."""
    system = system_text(profile, now, has_image=image_b64 is not None)
    user_text = question
    used = estimate_tokens(system) + estimate_tokens(user_text) + (budget.image_tokens if image_b64 else 0)

    # Keep the newest turns that fit.
    kept: list[Turn] = []
    for turn in reversed(history):
        cost = estimate_tokens(turn.question) + estimate_tokens(turn.answer) + 8
        if used + cost > budget.available:
            break
        kept.insert(0, turn)
        used += cost

    messages: list[dict] = [{"role": "system", "content": system}]
    for turn in kept:
        # Earlier images aren't resent; the text history is enough for follow-ups.
        messages.append({"role": "user", "content": turn.question})
        messages.append({"role": "assistant", "content": turn.answer})
    if image_b64:
        content: str | list[dict] = [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
            {"type": "text", "text": user_text},
        ]
    else:
        content = user_text
    messages.append({"role": "user", "content": content})
    return messages, used
