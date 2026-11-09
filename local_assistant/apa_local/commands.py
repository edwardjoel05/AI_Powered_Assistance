"""Voice commands that are handled directly, without the LLM.

Rule-based on purpose: a 2-4B model calling tools is slow and unreliable, and
"volume up" must work instantly and even when the LLM is down. Anything that isn't
clearly a command falls through to the LLM.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class Kind(str, Enum):
    VOLUME_UP = "volume_up"
    VOLUME_DOWN = "volume_down"
    VOLUME_SET = "volume_set"  # arg: percent
    VOLUME_GET = "volume_get"
    MUTE = "mute"
    UNMUTE = "unmute"
    BATTERY = "battery"
    TIME = "time"
    SHUTDOWN = "shutdown"
    REBOOT = "reboot"
    REPEAT = "repeat"
    STOP = "stop"  # stop talking
    REMEMBER = "remember"  # arg: text
    FORGET = "forget"  # arg: text
    FORGET_ALL = "forget_all"
    WHAT_DO_YOU_KNOW = "what_do_you_know"
    ONBOARD = "onboard"
    HELP = "help"
    STATUS = "status"


@dataclass(frozen=True)
class Command:
    kind: Kind
    arg: str | int | None = None


_WORD_NUMBERS = {
    "zero": 0, "ten": 10, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
    "a hundred": 100, "one hundred": 100, "max": 100, "maximum": 100, "full": 100,
    "half": 50,
}

# Polite filler stripped before matching ("hey, could you please turn it up").
_FILLER = re.compile(
    r"^(?:(?:hey|ok|okay|um|uh|so|alright|please|can you|could you|would you|will you|"
    r"i want you to|i'd like you to|i need you to)[\s,]+)+", re.I)
_NUM = r"(\d{1,3}|" + "|".join(sorted(map(re.escape, _WORD_NUMBERS), key=len, reverse=True)) + r")"
_VOL = r"(?:volume|sound|audio|voice)"


def _num(token: str) -> int:
    token = token.lower()
    value = int(token) if token.isdigit() else _WORD_NUMBERS[token]
    return max(0, min(100, value))


def normalize(text: str) -> str:
    t = text.lower().strip()
    t = re.sub(r"[^\w\s%']", " ", t)
    t = " ".join(t.split())
    return _FILLER.sub("", t).strip()


# Order matters: more specific patterns first.
_RULES: list[tuple[re.Pattern[str], Kind]] = [
    (re.compile(rf"^(?:set|change|put|turn)\s+(?:the\s+)?{_VOL}\s+(?:to|at)\s+{_NUM}\s*(?:%|percent)?$"), Kind.VOLUME_SET),
    (re.compile(rf"^{_VOL}\s+(?:to\s+|at\s+)?{_NUM}\s*(?:%|percent)?$"), Kind.VOLUME_SET),
    (re.compile(rf"^(?:what(?:'s| is) (?:the |my )?{_VOL}(?: level)?|how loud (?:is it|are you))$"), Kind.VOLUME_GET),
    (re.compile(rf"^(?:un ?mute|turn (?:the )?(?:{_VOL} |sound )?(?:back )?on|{_VOL} on|sound on)$"), Kind.UNMUTE),
    (re.compile(rf"^(?:mute|be quiet|silence|turn (?:the )?{_VOL} off|{_VOL} off)(?: (?:yourself|please|the {_VOL}))?$"), Kind.MUTE),
    (re.compile(rf"^(?:turn (?:the )?{_VOL} up|turn (?:it|yourself) up|{_VOL} up|louder|speak up|raise (?:the )?{_VOL}|increase (?:the )?{_VOL}|(?:be |talk |speak )?louder)(?: please)?$"), Kind.VOLUME_UP),
    (re.compile(rf"^(?:turn (?:the )?{_VOL} down|turn (?:it|yourself) down|{_VOL} down|quieter|softer|lower (?:the )?{_VOL}|decrease (?:the )?{_VOL}|(?:be |talk |speak )?(?:quieter|softer))(?: please)?$"), Kind.VOLUME_DOWN),
    (re.compile(r"^(?:what(?:'s| is) (?:the |my |your )?battery(?: level| life| percentage)?|how much battery(?: is left| do (?:i|you) have(?: left)?)?|battery(?: level| life| percentage| status)?|how(?:'s| is) (?:the |my |your )?battery)$"), Kind.BATTERY),
    (re.compile(r"^(?:what time is it|what(?:'s| is) the time|time)$"), Kind.TIME),
    (re.compile(r"^(?:shut ?down|power off|turn (?:yourself |the device )?off|shut (?:yourself )?off|switch off|power down)(?: the device| now)?$"), Kind.SHUTDOWN),
    (re.compile(r"^(?:restart|reboot)(?: yourself| the device)?$"), Kind.REBOOT),
    (re.compile(r"^(?:repeat(?: that)?|say (?:that|it) again|what did you (?:just )?say|come again)$"), Kind.REPEAT),
    (re.compile(r"^(?:stop|stop talking|cancel|never mind|nevermind|forget it|shush|shh)$"), Kind.STOP),
    (re.compile(r"^(?:forget everything|delete (?:my|all) (?:data|memories|memory|profile)|reset (?:my )?profile|erase (?:everything|my profile))$"), Kind.FORGET_ALL),
    (re.compile(r"^(?:forget|delete the note|stop remembering)(?: (?:that|about))?\s+(.+)$"), Kind.FORGET),
    (re.compile(r"^(?:please )?(?:remember|note|make a note|keep in mind|don't forget)(?: that)?\s+(.+)$"), Kind.REMEMBER),
    (re.compile(r"^(?:what do you (?:know|remember) about me|what(?:'s| is) my profile|who am i|tell me about me)$"), Kind.WHAT_DO_YOU_KNOW),
    (re.compile(r"^(?:set ?up (?:my )?profile|start (?:the )?(?:setup|set up|onboarding)|set me up|onboard me|redo (?:my )?profile|update my profile)$"), Kind.ONBOARD),
    (re.compile(r"^(?:help|what can you do|what can i (?:say|ask)|list (?:the )?commands)$"), Kind.HELP),
    (re.compile(r"^(?:status|are you (?:working|online|there)|system status)$"), Kind.STATUS),
]


_QUESTION_START = re.compile(r"^(?:where|what|when|who|how|if|whether|which)\b")


def parse(text: str) -> Command | None:
    """Return a Command if the utterance is clearly one, else None (send to the LLM)."""
    t = normalize(text)
    if not t:
        return None
    for pattern, kind in _RULES:
        m = pattern.match(t)
        if not m:
            continue
        if kind is Kind.VOLUME_SET:
            return Command(kind, _num(m.group(1)))
        if kind in (Kind.REMEMBER, Kind.FORGET):
            # "remember where I put my keys?" is a question for the LLM, not a note.
            if kind is Kind.REMEMBER and _QUESTION_START.match(m.group(1)):
                return None
            # Recover the original casing/punctuation for the stored text.
            arg = _original_tail(text, m.group(1))
            return Command(kind, arg)
        return Command(kind)
    return None


def _original_tail(original: str, normalized_tail: str) -> str:
    words = normalized_tail.split()
    if not words:
        return normalized_tail
    m = re.search(re.escape(words[0]), original, re.I)
    return original[m.start():].strip() if m else normalized_tail


HELP_TEXT = (
    "Hold the button and ask about what's in front of you. "
    "You can also say volume up, volume down, set volume to fifty, mute, battery, "
    "what time is it, repeat that, remember that, followed by anything, "
    "what do you know about me, or set up my profile."
)
