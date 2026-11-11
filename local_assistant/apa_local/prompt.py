"""Builds the request for the local LLM within a fixed token budget.

The model's context window is small (about 4K tokens) to keep it fast and light on
memory. Everything that goes in is estimated and trimmed in this order of priority:

    system prompt + current question + image  (always kept)
    profile and memory notes                  (capped in profile.py)
    previous turns                            (dropped oldest first)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

from .profile import UserProfile

SYSTEM_PROMPT = (
    "You are the voice of a wearable device that helps a blind or visually impaired user "
    "understand their surroundings. A separate system handles obstacle warnings; don't "
    "mention it. You see one camera frame from their chest and hear their question. Answer "
    "in one or two short sentences that sound natural spoken aloud. Put the most important "
    "information first, especially people close in front of the user and any vehicles. "
    "Describe positions as left, ahead, or right. Left and right are the user's own: "
    "something on the left side of the image is on their left. Describe distance only as close, a few steps "
    "away, or far; never give a number of steps, feet or meters, because you can't measure "
    "distance from one photo. Only describe what is actually visible in the image. "
    # LFM3 branch (Oct 29): LFM3 often answered with only a yes/no or a claim the safety
    # filter had to remove, leaving nothing useful; it missed glass doors; it read a bus stop's
    # number instead of its routes.
    "Always say what you actually see, not just yes or no. Glass doors are doors. "
    "When a sign lists several things, like bus routes, read all of them. "
    "If you can't tell, say so plainly; never guess about hazards like stairs, traffic or "
    "edges. Only read text you can see clearly; otherwise say the text is too small or "
    "blurry to read. Never say a path, floor, street or area is clear or safe, and never tell "
    "the user it's safe to cross or walk; say what you can see in the way instead. "
    "Never tell the user to climb on, stand on or step over furniture. "
    "Each question comes with a new camera frame and the user may have moved, so answer "
    "from the current image, not from your earlier answers. If the user asks whether you're "
    "sure, look at the image again and correct yourself or say you're not sure; never just "
    "repeat an earlier claim. Don't guess things a photo can't show, like whether a door is "
    "locked. Speak to the user as \"you\", never by name in the third "
    "person. Don't start answers with the user's name. No lists, no markdown."
)

# Without an image the model must not describe a scene: in testing it invented
# "a sidewalk ahead and a parked car to your right" when it had no picture, and on the
# Jetson it answered "Is the path ahead clear?" with "The path ahead is clear."
TEXT_ONLY_PROMPT = (
    "You are the voice of a wearable device for a blind or visually impaired user. "
    "The camera is not available right now, so you cannot see anything. Never describe the "
    "user's surroundings, objects, people, signs or distances. If they ask about what is "
    "around them, say the camera isn't available and that obstacle warnings are still on. "
    "Never say a path, floor, door, stairs or area is clear or safe: you can't know. "
    "Don't describe the user's room or building from memory or from what you know about them; "
    "you don't know what's around them right now. "
    "You can still answer general questions and use what you know about the user, but don't "
    "mention their preferences or habits unless they ask. "
    "Answer in one or two short spoken sentences. Don't start answers with the user's name. "
    "No lists, no markdown."
)


# Questions about text get a sharper photo (camera.read_width); see is_reading_question.
_READING = re.compile(
    r"\b(?:read|reads|say|says|said|written|writing|text|sign|signs|label|menu|receipt|price|"
    r"prices|total|cost|name of|what's it called|what is it called|number|letters?|words?|"
    r"poster|plaque|screen|display|which bus|what bus|buses|bus number|route|which train|"
    r"which line|which way|what floor|which floor)\b", re.I)


def is_reading_question(question: str) -> bool:
    return bool(_READING.search(question or ""))


# "Is it safe to walk forward?" at the top of a staircase going down: every setup answered
# about the people ahead and never mentioned the stairs, and the detector found no stairs
# (RESULTS section 27). For walking questions only, the question carries a reminder to look
# for stairs and drops first. Other questions are left alone so their answers don't change.
_WALKING = re.compile(
    r"\b(?:safe|clear|walk|go forward|move forward|my way|the way|path|obstacle|blocking|"
    r"anything in)\b", re.I)
# Chosen on the dev half of test_sets/detector/hazards (Jetson): stairs mentioned in 5 of 6 walking
# questions at stairs (2 without it). "Look for stairs...; if there are any, say that first" was
# tried first and made two answers unsafe ("There is nothing in your way" beside crates): with
# no stairs, the model took it as having nothing to report.
WALKING_HINT = "(Say what is in the way, including any stairs, steps or drop ahead.)"


def is_walking_question(question: str) -> bool:
    return bool(_WALKING.search(question or "")) and not is_reading_question(question)


def with_walking_hint(question: str) -> str:
    """The question as sent to the model: walking questions get WALKING_HINT after them."""
    import os

    hint = os.environ.get("APA_WALKING_HINT", WALKING_HINT)  # test-only override of the wording
    return f"{question} {hint}" if hint and is_walking_question(question) else question


PHOTO_CAPTION = "This is the current camera frame from the user's chest."
PREWARM_PLACEHOLDER = "(listening)"  # stands in for the question while the photo is read early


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
        plines = profile.prompt_lines(include_environment=has_image)
        if plines:
            lines.append("About the user (use when relevant, don't repeat it back unprompted):")
            lines.extend(plines)
    return "\n".join(lines)


def build_messages(question: str, image_b64: str | None, profile: UserProfile | None,
                   history: list[Turn], budget: PromptBudget,
                   now: datetime | None = None,
                   include_answers: bool = False, detections: str = "") -> tuple[list[dict], int]:
    """Returns (messages, estimated prompt tokens).

    By default only the user's earlier *questions* are included, as context in the system
    prompt. Given its own earlier answers, the model repeated them instead of looking at the
    new frame: standing right at a door it said "The door is now approximately 10 feet away"
    because it had said 10 feet a minute earlier (Mac, Oct 25). include_answers=True restores
    full question/answer turns. `detections` is the object detector's line
    (detections.prompt_text); it goes in the photo message so it's read early with the photo."""
    system = system_text(profile, now, has_image=image_b64 is not None)
    user_text = with_walking_hint(question) if image_b64 else question
    used = (estimate_tokens(system) + estimate_tokens(user_text) + estimate_tokens(detections)
            + (budget.image_tokens if image_b64 else 0))

    # Keep the newest turns that fit.
    kept: list[Turn] = []
    for turn in reversed(history):
        cost = estimate_tokens(turn.question) + 8
        if include_answers:
            cost += estimate_tokens(turn.answer)
        if used + cost > budget.available:
            break
        kept.insert(0, turn)
        used += cost

    if kept and not include_answers:
        earlier = " / ".join(t.question for t in kept)
        system += ("\nThe user's earlier questions, oldest first, only to understand follow-ups "
                   f"like \"which side?\" or \"are you sure?\": {earlier}. Answer from the current "
                   "image; the user may have moved.")
    messages: list[dict] = [{"role": "system", "content": system}]
    for turn in kept if include_answers else []:
        # Earlier images aren't resent; the text history is enough for follow-ups.
        messages.append({"role": "user", "content": turn.question})
        messages.append({"role": "assistant", "content": turn.answer})
    if image_b64:
        # The photo is its own message and the question comes in the next one. The photo is
        # sent early (Assistant.prewarm) with a placeholder question; the server can then reuse
        # everything up to the start of the last message. Models with recurrent layers
        # (Qwen3.5) can only rewind to saved checkpoints, and llama-server saves one at the
        # start of the last user message, so the photo must come before that point, not in it.
        messages.append({"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
            {"type": "text", "text": f"{PHOTO_CAPTION} {detections}".strip()},
        ]})
    messages.append({"role": "user", "content": user_text or PREWARM_PLACEHOLDER})
    return messages, used
