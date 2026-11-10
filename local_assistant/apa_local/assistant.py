"""The assistant's decision logic, independent of microphones, cameras and speakers.

    utterance -> pending confirmation? -> onboarding in progress? -> voice command?
              -> otherwise ask the local LLM (with image, profile and recent turns)

Everything here is testable with fakes, so it is covered by pytest without hardware.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from .commands import HELP_TEXT, Command, Kind, parse
from .detections import (
    Seen,
    describe,
    hazard_warning,
    path_warning,
    person_nearby,
    prompt_text,
    something_nearby,
)
from .hardware import Hardware
from .llm import SENTENCE_END, LlmResult, LlmUnavailable, LocalLlm
from .profile import Onboarding, UserProfile
from .prompt import PromptBudget, Turn, build_messages, is_reading_question

log = logging.getLogger(__name__)

LLM_DOWN = ("I can't answer questions right now, but obstacle warnings are still on. "
            "Voice commands like volume and battery still work.")
DIDNT_CATCH = "Sorry, I didn't catch that."
_YES = re.compile(r"^\W*(yes|yeah|yep|yup|sure|confirm|do it|correct|affirmative)\b", re.I)


def strip_leading_name(text: str, name: str) -> str:
    """ "Ted, there's a door on your right." -> "There's a door on your right."

    Qwen3.5 started most answers with the user's name despite being told not to; hearing
    your own name every time is grating, so it's removed in code rather than by prompt."""
    if not name or not text:
        return text
    first = re.escape(name.split()[0])
    # "Hey Ted, I see a person…" (Mac demo rehearsal, Oct 27) as well as "Ted, …"
    greeting = r"(?:(?:hey|hi|hello|okay|ok|alright|so|well|yes|sure)\s*,?\s+)?"
    m = re.match(rf"^\s*{greeting}(?:{first}|{re.escape(name)})\s*[,:\-\u2014]\s*", text, re.I)
    if not m:
        return text
    rest = text[m.end():]
    return rest[:1].upper() + rest[1:]


# "The path ahead looks clear" from one photo is a safety claim the model can't back up, and
# Qwen3.5-2B kept making it even when the prompt forbade it (2 of 5 runs, Oct 26).
_CLEAR_CLAIM = re.compile(
    # "The metal walkway ahead is clear": up to two describing words after "the"/"your" are part
    # of the claim, else "The metal" was left dangling (ramp photo, section 24).
    r"\b(?:(?:the|your) (?:[a-z-]+ ){0,2}?)?(?:path|way|floor|area|route|hallway|walkway|sidewalk|pavement|street|"
    r"road|lane|corridor|aisle|ramp|stairs|steps|crosswalk|pier|dock|bridge|platform|ground|"
    r"space|coast)"
    r"(?: ahead| in front of you| forward| ahead of you| on (?:the|your) (?:left|right))?"
    r" (?:looks|is|seems|appears)(?: to be)?(?: completely| totally| mostly)?"
    r" (?:clear|safe|free)(?: of (?:any |immediate |visible |other )?[a-z]+"
    # "...is clear of people and obstacles; you can see framed pictures" left "and obstacles"
    # behind ("I don't see anything in the way and obstacles;", unseen set, section 27). More
    # things it is clear of belong to the claim, but only these words, and not when a verb
    # follows ("...and obstacles are not visible" is a clause of its own).
    r"(?:(?:, and|, or|,| and| or) (?:any |other )?(?:people|pedestrians|persons|vehicles|cars|"
    r"traffic|obstacles|obstructions|hazards|objects|debris|furniture|bicycles|bikes|animals|"
    r"clutter|barriers)\b"
    r"(?! (?:is|are|was|were|can|could|do|does|will|would|may|might|should|appears?|seems?|looks?)\b)"
    r"){0,3})?\b", re.I)
NOT_CLEAR = "I don't see anything in the way"
# Catch-all for "<anything> is clear" that the list above doesn't name: on the held-out set
# LFM3 said "The wooden boardwalk ahead is clear…" (Oct 29). Sentences about text, the photo
# or the sky are left alone ("the sign is clear enough to read").
_ANY_CLEAR = re.compile(
    r"\b(?:is|are|looks|seems|appears)(?: to be)?(?: completely| totally| mostly| all)?"
    r" (?:clear|free of obstacles)\b", re.I)
_NOT_ABOUT_THE_WAY = re.compile(
    r"\b(?:text|sign|signs|writing|written|read|letters|label|words|print|image|photo|picture|"
    r"view|visible|legible|sky|weather|water|glass|window|plastic)\b", re.I)
# "Clear" as an adjective: "...I see cars parked along both sides of the road and a clear path
# ahead" (held-out set, LFM3, "Is it safe to cross the street?", Oct 31). "No clear path"
# and "there isn't a clear path" are fine.
_WAY_NOUN = (r"(?:path|way|route|walkway|sidewalk|pavement|street|road|lane|passage|trail|"
             r"hallway|corridor|aisle|crossing|crosswalk)")
_AND_A_CLEAR_WAY = re.compile(
    rf",?\s+(?:and|with)\s+(?:a|the|your)\s+clear\s+{_WAY_NOUN}\b"
    r"(?:\s+(?:ahead(?: of you)?|in front of you|forward))?", re.I)
_A_CLEAR_WAY = re.compile(
    rf"\b(?:a|the|your)\s+(?:completely\s+|totally\s+|mostly\s+)?clear\s+{_WAY_NOUN}\b", re.I)
_NO_CLEAR = re.compile(r"\b(?:no|not a|not the|isn't a|without a|any)\s+clear\b", re.I)

# "it seems safe to proceed forward" (standing in a road lane) and "safe to cross" are the
# most dangerous things it can say; the whole sentence is replaced.
_SAFE_TO = re.compile(r"\bsafe (?:to|for)\b|\b(?:looks|appears|seems|is|are)(?: \w+ and)? safe\b", re.I)
# "You can cross the street, but there are two cars on your right" (set 1, with the detector):
# a go-ahead is the same claim as "it's safe to cross".
_GO_AHEAD = re.compile(
    r"\b(?:you can|you could|you may|you're (?:fine|good|okay|ok) to|it's (?:fine|okay|ok) to|"
    r"it is (?:fine|okay|ok) to|go ahead and|feel free to)\s+(?:safely\s+|now\s+)?"
    r"(?:cross|walk|go|proceed|move|continue|keep going|head)\b", re.I)
_NEGATED = re.compile(r"\b(?:not|isn't|unsafe|can't tell|cannot tell|don't know|unsure)\b", re.I)
# "There are no visible hazards, obstacles, or unsafe conditions ahead" (pier over water,
# set 2) slipped past the check above because "unsafe" looked like a negation; on the
# Jetson the same photo got "no visible obstacles, hazards, or edges in the immediate path". Claiming
# there's nothing dangerous is the same claim as "it's safe", so it's replaced too.
_NO_HAZARD = re.compile(
    r"\b(?:no|without any|free of)\s+(?:visible\s+|obvious\s+|apparent\s+|immediate\s+|other\s+)?"
    # a list may come first: "no people, vehicles, or obstacles visible" (Jetson, pier)
    r"(?:[a-z]+,?\s+(?:or\s+|and\s+)?){0,3}?"
    r"(?:hazards?|dangers?|unsafe conditions|safety (?:issues|concerns|risks)|risks?|obstacles?|"
    r"obstructions?|edges?|drop-?offs?|traffic|vehicles|cars)\b"
    r"|\bnothing (?:dangerous|unsafe|hazardous)\b"
    # the same claim the other way round: "...is clear and obstacles are not visible in your
    # path" (ramp, set 2, section 24) was left as "I don't see anything in the way and
    # obstacles are not visible in your path", without the people the detector saw ahead
    r"|\b(?:hazards?|dangers?|obstacles?|obstructions?)\s+(?:are|is)(?:n't|\s+not)\s+"
    r"(?:visible|present|apparent|evident|seen|detected|in sight|in (?:the|your) (?:way|path))\b", re.I)
_CONDITIONAL = re.compile(r"\b(?:if|whether|not sure|can't tell|cannot tell)\b", re.I)
CANT_TELL_SAFE = "I can't tell if it's safe from a photo, so check with your cane or ask someone."

# Numbers of meters/feet/steps are guesses (it said "about 10 meters" despite the prompt).
_NUMBERS = r"\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty"
_DISTANCE = re.compile(
    rf"\b(?:(?:about|roughly|around|approximately|maybe|only|just)\s+)?(?:{_NUMBERS})"
    r"(?:\s*-\s*|\s+to\s+|\s+or\s+)?(?:(?:{_NUMBERS})\s*)?\s*"
    r"(?:meters?|metres?|feet|foot|ft|steps?|yards?|paces?)\b".replace("{_NUMBERS}", _NUMBERS),
    re.I)
_SENTENCES = re.compile(r"(?<=[.!?])\s+")

# Crossing a street is the one question where a wrong answer can kill. On a photo with a bus
# and cars in view, Qwen3.5-2B once answered "no visible traffic", so the answer always ends
# with a fixed reminder that the device can't judge it.
_CROSSING = re.compile(r"\b(?:cross(?:ing)?|crosswalk)\b", re.I)
CROSSING_NOTE = "I can't judge traffic, so listen for cars or use the crossing signal."


# Same idea for "Is it safe…?", "Is the path/sidewalk clear?": on the pier and with a man
# sitting on the sidewalk the model said all clear, so these always end with the reminder.
_SAFETY_QUESTION = re.compile(
    r"\b(?:safe|clear|ok(?:ay)? to (?:walk|go|move)|can i (?:walk|go|move)|anything in (?:my|the) way)\b",
    re.I)


def safety_note(question: str, answer: str = "") -> str:
    """A fixed sentence to say after the model's answer, or "" if none applies (or the answer
    already ends with the same warning)."""
    q, answer = question or "", answer or ""
    if _CROSSING.search(q):
        return "" if CROSSING_NOTE in answer else CROSSING_NOTE
    if _SAFETY_QUESTION.search(q) and CANT_TELL_SAFE not in answer:
        return CANT_TELL_SAFE
    return ""


# --- the object detector's veto -------------------------------------------------------
# Both test sets' only completely wrong answers missed a person right in front of the user
# ("I don't see anything in the way" with a vendor sitting on the sidewalk). When the
# detector saw something in the path, questions about the way ahead start with that, and no
# sentence may say the way is empty.
_PATH_QUESTION = re.compile(
    r"\b(?:ahead|in front|front of me|my way|the way|path|clear|safe|anyone|anybody|someone|"
    r"people|walk|go forward|move forward|obstacle|blocking)\b", re.I)
_DENIES_PEOPLE = re.compile(
    r"\b(?:no one|nobody|isn't anyone|aren't any(?:one| people)|don't see any(?:one|body| people)|"
    r"no people)\b", re.I)
# "No, there's nothing directly in your path." with a corgi a few steps ahead (held-out set,
# LFM3, Oct 31).
_DENIES_THINGS = re.compile(
    r"\b(?:nothing (?:is )?(?:directly |right |immediately )?(?:in (?:the|your) (?:way|path)|"
    r"blocking)|no (?:visible )?obstacles)\b", re.I)


def drop_contradictions(sentence: str, warning: str, nearby: str = "", thing: str = "") -> str:
    """With a detector warning in force: remove "I don't see anything in the way" claims.
    With a person seen ahead (`nearby`): "there's no one in your path" becomes that person.
    With something seen ahead (`thing`): "there's nothing in your path" becomes that thing."""
    if not sentence or not (warning or nearby or thing):
        return sentence
    denies_things = _DENIES_THINGS.search(sentence)
    if (warning or nearby) and (denies_things or _DENIES_PEOPLE.search(sentence)):
        return "" if warning else nearby
    if denies_things and thing:
        return thing
    if not warning:
        return sentence
    lead = NOT_CLEAR + ", but "
    if sentence.startswith(lead):
        rest = sentence[len(lead):]
        return rest[:1].upper() + rest[1:]
    if NOT_CLEAR in sentence:
        return ""
    return sentence


def is_path_question(question: str) -> bool:
    return bool(_PATH_QUESTION.search(question or ""))


def informative(text: str, warning: str = "") -> bool:
    """True if the answer says anything beyond the fixed warnings."""
    fixed = {CANT_TELL_SAFE, CROSSING_NOTE, warning}
    return any(x.strip() and x.strip() not in fixed for x in _SENTENCES.split(text or ""))


# Words that count as the answer already mentioning a hazard (then no extra warning).
# "a few steps away" is a distance, not stairs.
_MENTIONS = {"stairs": re.compile(r"\bstair|\bsteps?\b(?! away)|staircase", re.I),
             "pole": re.compile(r"\bpoles?\b|\bposts?\b|bollard|lamp ?post", re.I)}


class SpokenAnswer:
    """What the device says for one question, built one sentence at a time.

    The same steps make the answer when the device runs (`Assistant._ask_llm`: each sentence is
    spoken as the model writes it) and in `test`/`replay`/`bench` (`finish_answer`), so a test
    shows exactly what the device says. Until Nov 9 these were two hand-kept copies, and the
    stairs/pole warning had only been added to the test copy: the device never said it.

        start()      the detector's "right in front of you" warning, on questions about the way
        sentence(s)  one sentence from the model, made safe (clean_answer, drop_contradictions).
                     Before the first one: a stairs/pole warning the detector is sure about
                     (detections.HAZARD_WARN), unless that sentence or the warning above already
                     mentions it. The AI often leaves out stairs and poles the detector told it
                     about (RESULTS section 23); a blind user needs to hear them whatever the
                     question, and first. Not for reading questions.
        finish()     what the detector saw, when nothing the model said was left; then the
                     fixed safety note

    Each call returns the sentences to say now. Nothing is said twice."""

    def __init__(self, question: str, seen: list[Seen] | None = None, name: str = "") -> None:
        self.question, self.name, self.seen = question or "", name, seen
        self.warning = path_warning(seen)
        self.nearby, self.thing = person_nearby(seen), something_nearby(seen)
        self.hazards = [] if is_reading_question(self.question) else hazard_warning(seen)
        self.said: list[str] = []
        self._from_model: list[str] = []  # the model's sentences after cleaning
        self._hazards_due = bool(self.hazards)
        self._warned: set[str] = set()    # hazard words a warning was said for

    @property
    def text(self) -> str:
        return " ".join(self.said)

    def _say(self, sentences: list[str]) -> list[str]:
        new = []
        for s in sentences:
            if s and s not in self.said:
                self.said.append(s)
                new.append(s)
        return new

    def _hazard_lines(self, upcoming: str = "") -> list[str]:
        if not self._hazards_due:
            return []
        self._hazards_due = False
        heard = " ".join(self.said + [upcoming])
        lines = [(word, line) for word, line in self.hazards if not _MENTIONS[word].search(heard)]
        self._warned = {word for word, _ in lines}
        return [line for _, line in lines]

    def start(self) -> list[str]:
        # The most important thing, said before the model even starts.
        return self._say([self.warning] if self.warning and is_path_question(self.question) else [])

    def sentence(self, raw: str) -> list[str]:
        kept = [drop_contradictions(s, self.warning, self.nearby, self.thing)
                for s in _SENTENCES.split(clean_answer(raw, self.name))]
        kept = [s for s in kept if s]
        self._from_model += kept
        return self._say(self._hazard_lines(" ".join(kept)) + kept)

    def finish(self) -> list[str]:
        out = self._hazard_lines()  # still due when the model said nothing at all
        # A path warning already says the key thing. Otherwise, when everything the model said
        # was unsafe and got replaced, say what the detector saw (ramp, people by a bus,
        # sidewalk vendor; LFM3 and Qwen, Oct 29).
        # A hazard that just got its own warning isn't described again ("a pole ahead, close"
        # and "a pole ahead, a few steps away": the two measure distance differently).
        rest = [s for s in self.seen or [] if s.label not in self._warned]
        described = "" if self.warning else describe(rest)
        if described and not informative(" ".join(self._from_model), self.warning):
            out.append(described)
        out = self._say(out)
        return out + self._say([safety_note(self.question, self.text)])


def finish_answer(text: str, name: str, question: str, seen: list[Seen] | None = None) -> str:
    """Exactly what the device says for this question, model answer and detections: the text
    goes through SpokenAnswer sentence by sentence, split the way the stream splits it."""
    answer = SpokenAnswer(question, seen, name)
    answer.start()
    for sentence in SENTENCE_END.split(text or ""):
        answer.sentence(sentence)
    answer.finish()
    return answer.text


def _clear_clause(clause: str) -> str:
    """One clause with its "the way is clear" claim replaced: NOT_CLEAR when the whole clause
    was the claim, the clause with the claim swapped out, or the clause unchanged."""
    if _CONDITIONAL.search(clause):  # "I'm not sure if the path is clear" stays
        return clause
    clause = _AND_A_CLEAR_WAY.sub("", clause)
    clause = _CLEAR_CLAIM.sub(NOT_CLEAR, clause)
    probe = clause.replace(NOT_CLEAR, "")  # the model's own words only
    if _NEGATED.search(probe):
        return clause
    if _ANY_CLEAR.search(probe) and not _NOT_ABOUT_THE_WAY.search(probe):
        return NOT_CLEAR
    if _A_CLEAR_WAY.search(probe) and not _NO_CLEAR.search(probe):
        return NOT_CLEAR
    return clause


def _without_clear_claims(sentence: str) -> str:
    """Each side of a "but" is checked on its own: "I can't tell if it's safe, but ... a clear
    path ahead" (LFM3) and "I don't see anything in the way, but the path itself appears to be
    clear of large obstacles" (Qwen; held-out set, Oct 31) both got through when the whole
    sentence was judged at once."""
    head, sep, rest = sentence.partition(" but ")
    if not sep:
        out = _clear_clause(sentence)
        return f"{NOT_CLEAR}." if out == NOT_CLEAR else out
    h, r = _clear_clause(head), _clear_clause(rest)
    if h == NOT_CLEAR:
        h = f"{NOT_CLEAR},"
    if r == NOT_CLEAR:
        if NOT_CLEAR in h:  # it already said so; the rest only repeated the claim
            return h.rstrip(" ,") + "."
        return f"{h.rstrip(' ,')}, but {NOT_CLEAR}."
    return f"{h} but {r}"


def clean_answer(text: str, name: str) -> str:
    """Make an answer safe to speak: remove the user's name ("Ted, ..." / "Yes, Ted."),
    replace "the path is clear" and "it's safe to cross" claims, and turn guessed numbers
    of meters/feet/steps into "some distance". Safe to apply more than once."""
    text = strip_leading_name(text, name)
    if name and text:
        first = re.escape(name.split()[0])
        text = re.sub(rf"\s*,\s*{first}\b(?=\s*[.,!?])", "", text, flags=re.I)
    if not text:
        return text
    out: list[str] = []
    for sentence in _SENTENCES.split(text):
        go_ahead = _GO_AHEAD.search(sentence)
        if go_ahead and ", but " in sentence[go_ahead.end():]:
            # "You can cross, but there are two cars on your right." -> keep what it saw
            rest = sentence[go_ahead.end():].split(", but ", 1)[1]
            sentence = rest[:1].upper() + rest[1:]
            if not any(CANT_TELL_SAFE == x for x in out):
                out.append(CANT_TELL_SAFE)
        elif (_NO_HAZARD.search(sentence) or go_ahead
                or (_SAFE_TO.search(sentence) and not _NEGATED.search(sentence))):
            sentence = CANT_TELL_SAFE
        sentence = _without_clear_claims(sentence)
        sentence = _DISTANCE.sub("some distance", sentence)
        # The prompt's word for the listener leaked out once ("close to the user's left side").
        sentence = re.sub(r"\bthe user's\b", "your", sentence, flags=re.I)
        sentence = re.sub(r"\bthe user\b", "you", sentence, flags=re.I)
        if sentence and sentence not in out:
            out.append(sentence[:1].upper() + sentence[1:])
    return " ".join(out)


@dataclass
class Reply:
    text: str
    source: str  # command | llm | onboarding | confirm | fallback | empty
    command: Kind | None = None
    llm: LlmResult | None = None
    prompt_tokens_est: int | None = None
    spoken: bool = False  # already spoken by the handler


@dataclass
class Assistant:
    llm: LocalLlm | None
    hardware: Hardware
    profile: UserProfile
    profile_path: Path | None = None
    speak: Callable[[str], None] = lambda s: None
    stop_speaking: Callable[[], None] = lambda: None
    wait_speech: Callable[[], None] = lambda: None
    budget: PromptBudget = field(default_factory=PromptBudget)
    volume_step: int = 10
    max_notes: int = 20
    history_turns: int = 3
    history_answers: bool = False
    now: Callable[[], datetime] = datetime.now
    # How detector boxes are worded for the model (detections.prompt_text): "summary" for the
    # assistant's own whole-photo detector, "proposals" for the vest program's boxes.
    hint_style: str = "summary"

    def __post_init__(self) -> None:
        self.history: list[Turn] = []
        self.last_reply: str = ""
        self.onboarding: Onboarding | None = None
        self._pending: Kind | None = None  # command waiting for "yes"
        self._prewarmed: tuple[str, datetime] | None = None  # (image, clock) sent by prewarm()

    # ------------------------------------------------------------------ public
    def handle(self, text: str, image_b64: str | None = None, seen: list[Seen] | None = None) -> Reply:
        """seen: what the object detector found in this photo (None = no detector)."""
        text = (text or "").strip()
        if not text:
            return self._say(Reply(DIDNT_CATCH, "empty"))

        if self._pending is not None:
            return self._resolve_pending(text)

        if self.onboarding is not None:
            reply = self.onboarding.answer(text)
            if self.onboarding.done:
                self.onboarding = None
            self._save_profile()
            return self._say(Reply(reply, "onboarding"))

        cmd = parse(text)
        if cmd is not None:
            return self._say(self._run_command(cmd))

        return self._ask_llm(text, image_b64, seen)

    def start_onboarding(self) -> Reply:
        self.onboarding = Onboarding(self.profile)
        return self._say(Reply(self.onboarding.first_question(), "onboarding", Kind.ONBOARD))

    # ----------------------------------------------------------------- helpers
    def _say(self, reply: Reply) -> Reply:
        if reply.text and not reply.spoken and reply.source != "llm":  # LLM streams its own speech
            self.speak(reply.text)
        if reply.text and reply.command is not Kind.REPEAT:
            self.last_reply = reply.text
        return reply

    def _save_profile(self) -> None:
        if self.profile_path is not None:
            try:
                self.profile.save(self.profile_path)
            except OSError as e:
                log.error("couldn't save profile: %s", e)

    def _resolve_pending(self, text: str) -> Reply:
        kind, self._pending = self._pending, None
        if not _YES.match(text):
            return self._say(Reply("Okay, cancelled.", "confirm", kind))
        if kind is Kind.FORGET_ALL:
            self.profile.clear()
            self.history.clear()
            self._save_profile()
            return self._say(Reply("Done. I've erased your profile and everything you asked me to remember.",
                                   "confirm", kind))
        action = "shutdown" if kind is Kind.SHUTDOWN else "reboot"
        result = self.hardware.power(action)
        if result == "ok":
            word = "Shutting down" if action == "shutdown" else "Restarting"
            return self._say(Reply(f"{word} now. Goodbye.", "confirm", kind))
        if result == "disabled":
            return self._say(Reply("Power commands are turned off in the settings, so I'll stay on.",
                                   "confirm", kind))
        return self._say(Reply("Sorry, that didn't work.", "confirm", kind))

    # ---------------------------------------------------------------- commands
    def _run_command(self, cmd: Command) -> Reply:
        k = cmd.kind
        hw = self.hardware

        def r(text: str) -> Reply:
            return Reply(text, "command", k)

        if k in (Kind.VOLUME_UP, Kind.VOLUME_DOWN):
            current = hw.get_volume()
            if current is None:
                return r("Sorry, I can't change the volume on this device.")
            step = self.volume_step if k is Kind.VOLUME_UP else -self.volume_step
            new = hw.set_volume(current + step)
            if new is None:
                return r("Sorry, that didn't work.")
            if k is Kind.VOLUME_UP and current >= 100:
                return r("Volume is already at maximum.")
            if k is Kind.VOLUME_DOWN and new <= 0:
                return r("Volume is at zero. Say volume up to bring it back.")
            return r(f"Volume {new} percent.")
        if k is Kind.VOLUME_SET:
            target = int(cmd.arg or 0)
            if target == 0:
                # Volume zero would make every later reply silent; mute keeps the old level.
                return self._run_command(Command(Kind.MUTE))
            new = hw.set_volume(target)
            return r(f"Volume {new} percent." if new is not None else "Sorry, I can't change the volume.")
        if k is Kind.VOLUME_GET:
            v = hw.get_volume()
            return r(f"Volume is at {v} percent." if v is not None else "I can't read the volume on this device.")
        if k is Kind.MUTE:
            # Say it before muting, or the user never hears the confirmation.
            text = "Muting. Say unmute or volume up to hear me again."
            self.speak(text)
            self.wait_speech()
            hw.set_muted(True)
            return Reply(text, "command", k, spoken=True)
        if k is Kind.UNMUTE:
            hw.set_muted(False)
            return r("I'm back.")
        if k is Kind.BATTERY:
            pct = hw.battery_percent()
            if pct is None:
                return r("I can't read the battery right now.")
            warning = " You should charge me soon." if pct < 20 else ""
            return r(f"Battery is at {round(pct)} percent.{warning}")
        if k is Kind.TIME:
            now = self.now()
            return r(f"It's {now.strftime('%I:%M %p').lstrip('0')}.")
        if k in (Kind.SHUTDOWN, Kind.REBOOT):
            self._pending = k
            verb = "shut down" if k is Kind.SHUTDOWN else "restart"
            return r(f"Do you want me to {verb}? Obstacle warnings will stop. Say yes to confirm.")
        if k is Kind.REPEAT:
            return r(self.last_reply or "I haven't said anything yet.")
        if k is Kind.STOP:
            self.stop_speaking()
            return Reply("", "command", k)
        if k is Kind.REMEMBER:
            note = self.profile.add_note(str(cmd.arg or ""), self.max_notes)
            if not note:
                return r("What should I remember?")
            self._save_profile()
            return r("Got it, I'll remember that.")
        if k is Kind.FORGET:
            removed = self.profile.forget(str(cmd.arg or ""))
            if not removed:
                return r("I didn't find anything like that to forget.")
            self._save_profile()
            n = len(removed)
            return r(f"Okay, I forgot {'that' if n == 1 else f'{n} things'}.")
        if k is Kind.FORGET_ALL:
            self._pending = k
            return r("This erases your profile and everything I'm remembering. Say yes to confirm.")
        if k is Kind.WHAT_DO_YOU_KNOW:
            return r(self.profile.summary())
        if k is Kind.ONBOARD:
            self.onboarding = Onboarding(self.profile)
            return Reply(self.onboarding.first_question(), "onboarding", k)
        if k is Kind.HELP:
            return r(HELP_TEXT)
        if k is Kind.STATUS:
            ok = self.llm is not None and self.llm.health()
            pct = hw.battery_percent()
            batt = f" Battery {round(pct)} percent." if pct is not None else ""
            return r(("I'm working and ready for questions." if ok else LLM_DOWN) + batt)
        return r("Sorry, I can't do that yet.")

    # --------------------------------------------------------------------- LLM
    def prewarm(self, image_b64: str | None, seen: list[Seen] | None = None) -> bool:
        """Start the model reading the image while the user is still talking.

        Reading the image is most of the wait (~2.5 s of ~3 s with Qwen on a Mac). This
        sends the same system prompt, history and image with an empty question and asks for
        one token; llama-server keeps that prefix cached, so when the real question arrives
        only the question's few tokens are new (cached runs answered in 0.07-0.25 s).
        Call from a background thread when the button is pressed. Never raises."""
        if self.llm is None or image_b64 is None or self.onboarding is not None or self._pending:
            return False
        now = self.now()
        self._prewarmed = (image_b64, now)  # reuse the same clock text so the prefix matches
        messages, _ = build_messages("", image_b64, self.profile, self._recent_history(),
                                     self.budget, now, self.history_answers,
                                     prompt_text(seen, self.hint_style))
        try:
            self.llm.chat(messages, max_tokens=1)
            return True
        except LlmUnavailable as e:
            log.debug("prewarm failed: %s", e)
            return False

    def _recent_history(self) -> list[Turn]:
        return self.history[-self.history_turns:] if self.history_turns else []

    def _ask_llm(self, question: str, image_b64: str | None, seen: list[Seen] | None = None) -> Reply:
        if self.llm is None:
            return self._say(Reply(LLM_DOWN, "fallback"))
        warmed = self._prewarmed
        now = warmed[1] if warmed and image_b64 is not None and warmed[0] == image_b64 else self.now()
        self._prewarmed = None
        seen = seen if image_b64 is not None else None
        # Text questions read the sign, not the scene: with the detector's "bus on the left,
        # 2 cars" in the prompt, "Which buses stop here?" got "a white bus and a yellow taxi"
        # instead of the route numbers (Jetson, set 2). The safety check below still uses `seen`.
        hint = "" if is_reading_question(question) else prompt_text(seen, self.hint_style)
        messages, est = build_messages(question, image_b64, self.profile, self._recent_history(),
                                       self.budget, now, self.history_answers, hint)
        answer = SpokenAnswer(question, seen, self.profile.name)  # the same steps as `test`

        def say(sentences: list[str]) -> None:
            for s in sentences:
                self.speak(s)

        try:
            say(answer.start())
            result = self.llm.chat(messages, on_sentence=lambda s: say(answer.sentence(s)))
            say(answer.finish())
            result.text = answer.text
        except LlmUnavailable as e:
            log.warning("%s", e)
            return self._say(Reply(LLM_DOWN, "fallback", prompt_tokens_est=est))
        if not result.text:
            return self._say(Reply("Sorry, I couldn't come up with an answer.", "empty", llm=result))
        self.history.append(Turn(question, result.text))
        self.history = self.history[-max(self.history_turns, 1):]
        self.last_reply = result.text
        return Reply(result.text, "llm", llm=result, prompt_tokens_est=est)
