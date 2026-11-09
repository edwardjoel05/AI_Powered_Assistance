"""Personalization: who the user is, where they usually are, and things they asked
the device to remember. Stored as a small JSON file on the device only.

The profile is turned into a few lines of text in the system prompt, capped so it
can't crowd out the image and question in a small context window.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path


@dataclass
class Note:
    text: str
    created: str  # ISO timestamp


@dataclass
class UserProfile:
    name: str = ""
    occupation: str = ""
    environment: str = ""  # e.g. "academic buildings at Villanova, mostly indoors"
    preferences: str = ""  # e.g. "keep answers very short", "use feet not meters"
    notes: list[Note] = field(default_factory=list)
    onboarded: bool = False

    # ---- persistence ----
    @classmethod
    def load(cls, path: Path) -> "UserProfile":
        if not path.is_file():
            return cls()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            # A corrupt file must never stop the device from working.
            return cls()
        notes = [Note(**n) for n in data.pop("notes", []) if isinstance(n, dict) and "text" in n]
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(notes=notes, **known)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temp file then rename, so a power cut can't leave half a file.
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".profile-", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)
        os.replace(tmp, path)

    # ---- memory notes ----
    def add_note(self, text: str, max_notes: int) -> str:
        text = normalize_note(text)
        if not text:
            return ""
        lowered = text.lower()
        self.notes = [n for n in self.notes if n.text.lower() != lowered]
        self.notes.append(Note(text=text, created=datetime.now().isoformat(timespec="seconds")))
        if len(self.notes) > max_notes:
            self.notes = self.notes[-max_notes:]
        return text

    def forget(self, query: str) -> list[str]:
        """Remove notes containing every word of the query. Returns removed notes."""
        words = [w for w in re.findall(r"[a-z0-9']+", query.lower()) if w not in _STOPWORDS]
        if not words:
            return []
        removed = [n.text for n in self.notes if all(w in n.text.lower() for w in words)]
        self.notes = [n for n in self.notes if n.text not in removed]
        return removed

    def clear(self) -> None:
        self.name = self.occupation = self.environment = self.preferences = ""
        self.notes = []
        self.onboarded = False

    # ---- prompt text ----
    def prompt_lines(self, max_chars: int = 900, include_environment: bool = True) -> list[str]:
        """Profile as short lines for the system prompt, newest notes first, capped.

        include_environment=False is used when there's no camera: given "usually in: their
        room", Qwen3.5 made up "I know Ted's room has [a door] on his left"."""
        lines = []
        if self.name:
            lines.append(f"The user's name is {self.name}.")
        if self.occupation:
            lines.append(f"Occupation: {self.occupation}.")
        if self.environment and include_environment:
            lines.append(f"Usually in: {self.environment}.")
        if self.preferences:
            lines.append(f"Preferences: {self.preferences}.")
        budget = max_chars - sum(len(line) + 1 for line in lines)
        kept = []
        for note in reversed(self.notes):
            entry = f"- {note.text}"
            if len(entry) + 1 > budget:
                break
            kept.append(entry)
            budget -= len(entry) + 1
        if kept:
            lines.append("Things the user asked you to remember:")
            lines.extend(kept)
        return lines

    def summary(self) -> str:
        """Spoken answer to 'what do you know about me'."""
        parts = []
        if self.name:
            parts.append(f"Your name is {self.name}.")
        if self.occupation:
            parts.append(f"Your occupation is {self.occupation}.")
        if self.environment:
            parts.append(f"You're usually in {self.environment}.")
        if self.preferences:
            parts.append(f"You asked me to {self.preferences}.")
        if self.notes:
            n = len(self.notes)
            parts.append(f"I'm remembering {n} thing{'s' if n != 1 else ''} for you, "
                         f"most recently: {to_second_person(self.notes[-1].text)}.")
        return " ".join(parts) or "I don't know anything about you yet. Say set up my profile to start."


_STOPWORDS = {"the", "a", "an", "about", "that", "my", "is", "of", "to", "what", "i", "you"}


def to_second_person(note: str) -> str:
    """Stored notes say "the user"; read them back to the user as "you"."""
    t = re.sub(r"\bthe user's\b", "your", note, flags=re.I)
    t = re.sub(r"\bthe user is\b", "you are", t, flags=re.I)
    return re.sub(r"\bthe user\b", "you", t, flags=re.I)


def normalize_note(text: str) -> str:
    t = " ".join(text.strip().split()).rstrip(".!?")
    t = re.sub(r"^(that|this)\s+", "", t, flags=re.I)
    # "my keys are on the desk" -> "the user's keys are on the desk" keeps the LLM's
    # perspective clear when the note is read back in the prompt.
    t = re.sub(r"\bmy\b", "the user's", t, flags=re.I)
    t = re.sub(r"\bI am\b|\bI'm\b", "the user is", t, flags=re.I)
    t = re.sub(r"\bI\b", "the user", t)
    return t[:200]


# ---------------------------------------------------------------------------
# Onboarding: a short spoken interview that fills in the profile.
# ---------------------------------------------------------------------------

ONBOARDING_STEPS = [
    ("name", "Let's set up your profile. What's your name?"),
    ("occupation", "What do you do? For example, student, teacher, or retired."),
    ("environment", "Where will you usually use me? For example, campus buildings, home, or outdoors in the city."),
    ("preferences", "Anything about how I should talk to you? For example, keep it short, or use feet. Say skip for none."),
]

_SKIP = re.compile(r"^\s*(skip|none|no|nothing|nope|pass|no thanks)\W*$", re.I)
# Spoken answers start with filler ("Hello, well, I'm Ted"); strip it before saving.
_FILLER = re.compile(
    r"^(?:(?:hello|hi|hey|well|um+|uh+|so|okay|ok|yeah|yes|sure|oh|alright|hmm+|like|"
    r"good morning|good afternoon|good evening)\b[\s,.!]*)+", re.I)
_LEADING = {
    "occupation": re.compile(
        r"^(?:i'm currently an?|i am currently an?|i'm an?|i am an?|i'm|i am|i work as an?|"
        r"i work as|i work in|i do|i study|currently an?|an?)\s+", re.I),
    "environment": re.compile(
        r"^(?:mostly|usually|probably|i'll be|i will be|i'm in|i am in|i'm at|i am at|"
        r"i'm usually in|i'm mostly in|i(?:'ll| will)? use (?:you|it|this) (?:in|at|on|around)|"
        r"in|at|on)\s+", re.I),
    "preferences": re.compile(r"^(?:please|just|can you|could you)\s+", re.I),
}
_TRAILING = re.compile(r"[\s,]+(?:right now|at the moment|for now|i guess|i think|thanks|thank you)$", re.I)
_NAME_INTRO = re.compile(r"\b(?:my name is|my name's|name is|i'm|i am|call me|it's|it is|this is)\s+(.+)$", re.I)
# Words that are never a first name; seeing one means we misheard.
_NOT_NAMES = {
    "can", "you", "hear", "me", "what", "the", "is", "are", "i", "a", "it", "this", "that",
    "my", "name", "do", "does", "how", "who", "where", "why", "test", "testing", "hello", "hi",
    "hey", "yes", "no", "okay", "ok", "um", "uh", "well", "so", "sorry", "wait", "one", "two",
    "thanks", "thank", "please", "here", "now", "and", "but", "right",
}


def _strip_filler(t: str) -> str:
    prev = None
    while prev != t:
        prev = t
        t = _FILLER.sub("", t).strip()
    return t


def looks_valid(value: str) -> bool:
    """False for empty answers and leftovers of non-speech tags like "[MUSIC PLAYING]"."""
    return bool(value) and not re.search(r"[\[\]()*]", value) and bool(re.search(r"[A-Za-z]{2}", value))


def profile_needs_redo(p: "UserProfile") -> bool:
    """Profiles saved by older versions could hold greetings or noise tags."""
    if not p.onboarded:
        return False
    if p.name and not extract_name(p.name):
        return True
    return any(v and not looks_valid(v) for v in (p.name, p.occupation, p.environment, p.preferences))


def extract_name(text: str) -> str:
    """Best guess at a first (and maybe last) name, or "" if it doesn't look like one."""
    t = " ".join(re.sub(r"\[[^\]]*\]?|\([^)]*\)", " ", text).split()).rstrip(".!?")
    m = _NAME_INTRO.search(t)
    t = m.group(1) if m else _strip_filler(t)
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z'-]*", t)][:2]
    if not words or words[0].lower() in _NOT_NAMES:
        return ""
    if len(words) == 2 and words[1].lower() in _NOT_NAMES:
        words = words[:1]
    return " ".join(w[0].upper() + w[1:].lower() for w in words)


def clean_answer(field_name: str, text: str) -> str:
    if field_name == "name":
        return extract_name(text)
    t = " ".join(text.strip().split()).rstrip(".!?")
    prev = None
    while prev != t:  # filler and lead-ins can alternate: "well, I'm in, um, ..."
        prev = t
        t = _strip_filler(t)
        pattern = _LEADING.get(field_name)
        if pattern:
            t = pattern.sub("", t).strip()
        t = _TRAILING.sub("", t).strip(" ,")
    # Stored for the model to read, so first person becomes third person.
    t = re.sub(r"\bmy\b", "their", t, flags=re.I)
    return t[:120]


class Onboarding:
    """Step through ONBOARDING_STEPS one answer at a time.

    The name is repeated back for a yes/no check, because a misheard name would
    otherwise be used in every answer from then on."""

    def __init__(self, profile: UserProfile) -> None:
        self.profile = profile
        self.step = 0
        self._pending_name: str | None = None
        self._retried = -1

    @property
    def done(self) -> bool:
        return self.step >= len(ONBOARDING_STEPS)

    def first_question(self) -> str:
        return ONBOARDING_STEPS[0][1]

    def _next(self) -> str:
        self.step += 1
        if self.done:
            self.profile.onboarded = True
            who = f", {self.profile.name}" if self.profile.name else ""
            return f"Thanks{who}. You're all set. Hold the button and ask me anything."
        return ONBOARDING_STEPS[self.step][1]

    def answer(self, text: str) -> str:
        """Record an answer; return the next thing to say."""
        if re.search(r"\b(cancel|stop|quit) (setup|set up|onboarding)\b|^\s*cancel\W*$", text, re.I):
            self.step = len(ONBOARDING_STEPS)
            return "Okay, I stopped the setup. Your answers so far are saved."
        field_name, _ = ONBOARDING_STEPS[self.step]

        if field_name == "name":
            return self._answer_name(text)

        if _SKIP.match(text):
            return self._next()
        value = clean_answer(field_name, text)
        if not looks_valid(value):
            # Nothing usable was heard (noise, "[MUSIC PLAYING]"); ask once more, then move on.
            if self._retried != self.step:
                self._retried = self.step
                return "Sorry, I didn't catch that. " + ONBOARDING_STEPS[self.step][1]
            return self._next()
        setattr(self.profile, field_name, value)
        return self._next()

    def _answer_name(self, text: str) -> str:
        if self._pending_name is not None:
            if _YES_WORD.match(text):
                self.profile.name = self._pending_name
                self._pending_name = None
                return self._next()
            # "No, it's Ted" carries the correction; a bare "no" means ask again.
            correction = extract_name(_NO_WORD.sub("", text))
            self._pending_name = None
            if not correction:
                return "Sorry about that. What should I call you?"
            text = correction
        if _SKIP.match(text):
            return self._next()
        name = extract_name(text)
        if not name:
            return "Sorry, I didn't get your name. What should I call you? Or say skip."
        self._pending_name = name
        return f"I heard {name}. Is that right?"


_YES_WORD = re.compile(r"^\W*(yes|yeah|yep|yup|correct|right|that's right|sure)\b", re.I)
_NO_WORD = re.compile(r"^\W*(no|nope|nah|wrong|not quite)\b[\s,.!]*(?:it's|its|it is|my name is)?\s*", re.I)
