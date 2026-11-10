import json
from datetime import datetime

import pytest

from apa_local.assistant import LLM_DOWN, Assistant
from apa_local.commands import Kind
from apa_local.hardware import FakeHardware
from apa_local.llm import LlmResult, LlmUnavailable
from apa_local.profile import UserProfile


class FakeLlm:
    def __init__(self, answer="There is a door ahead on your left.", fail=False):
        self.answer = answer
        self.fail = fail
        self.calls = []
        self.max_tokens_seen = []

    def health(self):
        return not self.fail

    def chat(self, messages, on_sentence=None, max_tokens=None, cache_prompt=True):
        self.calls.append(messages)
        self.max_tokens_seen.append(max_tokens)
        if self.fail:
            raise LlmUnavailable("down")
        if on_sentence and self.answer:
            on_sentence(self.answer)
        return LlmResult(text=self.answer, first_sentence_s=0.1, total_s=0.2)


@pytest.fixture
def setup(tmp_path):
    spoken = []
    stopped = []
    llm = FakeLlm()
    hw = FakeHardware(volume=50, battery=64.4)
    a = Assistant(llm=llm, hardware=hw, profile=UserProfile(), profile_path=tmp_path / "p.json",
                  speak=spoken.append, stop_speaking=lambda: stopped.append(1),
                  now=lambda: datetime(2026, 10, 27, 14, 5))
    return a, llm, hw, spoken, stopped


def test_question_goes_to_llm_with_image(setup):
    a, llm, hw, spoken, _ = setup
    r = a.handle("Where is the door?", "IMG")
    assert r.source == "llm"
    assert spoken == ["There is a door ahead on your left."]  # spoken once, by streaming
    assert "IMG" in str(llm.calls[0][-2]) and llm.calls[0][-1]["content"] == "Where is the door?"


def test_commands_never_call_llm(setup):
    a, llm, hw, spoken, _ = setup
    assert a.handle("volume up").text == "Volume 60 percent."
    assert hw.volume == 60
    assert a.handle("turn it down").text == "Volume 50 percent."
    assert a.handle("set volume to 80").text == "Volume 80 percent."
    assert "64 percent" in a.handle("battery").text
    assert a.handle("what time is it").text == "It's 2:05 PM."
    assert llm.calls == []


def test_volume_limits_and_zero(setup):
    a, _, hw, _, _ = setup
    hw.volume = 100
    assert "maximum" in a.handle("louder").text
    r = a.handle("set volume to 0")
    assert r.command is Kind.MUTE and hw.muted  # volume 0 mutes instead
    assert a.handle("unmute").text == "I'm back." and not hw.muted


def test_mute_speaks_before_muting(tmp_path):
    events = []
    hw = FakeHardware()
    orig = hw.set_muted
    hw.set_muted = lambda m: (events.append(("mute", m)), orig(m))
    a = Assistant(llm=FakeLlm(), hardware=hw, profile=UserProfile(),
                  speak=lambda s: events.append(("say", s)),
                  wait_speech=lambda: events.append(("wait",)))
    r = a.handle("mute")
    assert [e[0] for e in events] == ["say", "wait", "mute"]
    assert r.spoken


def test_low_battery_warning(setup):
    a, _, hw, _, _ = setup
    hw.battery = 12
    assert "charge" in a.handle("how much battery is left").text
    hw.battery = None
    assert "can't read" in a.handle("battery").text


def test_llm_down_fail_safe(setup):
    a, llm, hw, spoken, _ = setup
    llm.fail = True
    r = a.handle("What's in front of me?", "IMG")
    assert r.source == "fallback" and r.text == LLM_DOWN
    assert "obstacle warnings are still on" in spoken[-1]
    # Commands still work without the LLM.
    assert a.handle("volume up").text == "Volume 60 percent."


def test_no_llm_configured():
    a = Assistant(llm=None, hardware=FakeHardware(), profile=UserProfile())
    assert a.handle("hello?").source == "fallback"


def test_shutdown_needs_confirmation_and_permission(setup):
    a, _, hw, _, _ = setup
    r = a.handle("shut down")
    assert "Say yes" in r.text and hw.power_calls is None
    r = a.handle("no")
    assert r.text == "Okay, cancelled." and hw.power_calls is None
    a.handle("shut down")
    r = a.handle("yes")
    assert hw.power_calls == ["shutdown"]
    assert "turned off in the settings" in r.text  # allow_power_commands is False
    hw.allow_power_commands = True
    a.handle("restart")
    assert "Restarting" in a.handle("yeah do it").text


def test_repeat_and_stop(setup):
    a, _, _, spoken, stopped = setup
    assert "haven't said" in a.handle("repeat that").text
    a.handle("Where is the door?")
    assert a.handle("say that again").text == "There is a door ahead on your left."
    assert a.handle("repeat").text == "There is a door ahead on your left."
    r = a.handle("stop")
    assert stopped == [1] and r.text == ""


def test_remember_forget_persist(setup, tmp_path):
    a, llm, _, _, _ = setup
    assert "remember" in a.handle("Remember that my office is room 210").text
    saved = UserProfile.load(tmp_path / "p.json")
    assert saved.notes[0].text == "the user's office is room 210"
    a.handle("What's around me?")
    assert "office is room 210" in llm.calls[-1][0]["content"]  # memory reaches the prompt
    assert "forgot that" in a.handle("forget the office").text
    assert UserProfile.load(tmp_path / "p.json").notes == []


def test_forget_all_needs_yes(setup, tmp_path):
    a, _, _, _, _ = setup
    a.profile.name = "Ted"
    a.handle("forget everything")
    a.handle("nope")
    assert a.profile.name == "Ted"
    a.handle("forget everything")
    a.handle("yes")
    assert a.profile.name == "" and UserProfile.load(tmp_path / "p.json").name == ""


def test_onboarding_through_assistant(setup, tmp_path):
    a, llm, _, spoken, _ = setup
    a.start_onboarding()
    assert "name" in spoken[-1].lower()
    a.handle("I'm Ted")
    a.handle("yes")
    a.handle("I'm a student")
    a.handle("academic buildings")
    # "volume up" during onboarding is treated as an answer, not a command
    r = a.handle("keep it short")
    assert r.source == "onboarding" and "all set" in r.text
    saved = UserProfile.load(tmp_path / "p.json")
    assert (saved.name, saved.occupation, saved.preferences) == ("Ted", "student", "keep it short")
    assert "Ted" in a.handle("what do you know about me").text
    a.handle("Is the hallway clear?", "IMG")  # usual location is only given with a photo
    assert "academic buildings" in llm.calls[-1][0]["content"]


def test_follow_up_gets_earlier_questions_not_answers(setup):
    a, llm, _, _, _ = setup
    a.handle("Is there a chair?", "IMG1")
    a.handle("Which side?", "IMG2")
    roles = [m["role"] for m in llm.calls[-1]]
    assert roles == ["system", "user", "user"]  # system, photo, question
    system = llm.calls[-1][0]["content"]
    assert "Is there a chair?" in system
    assert "There is a door ahead on your left." not in system


def test_door_distance_regression():
    # Mac, Oct 25: "approximately how far is that door?" -> "about 10 feet"; then, standing
    # at the door, "How far is the door now?" -> "now approximately 10 feet". The second
    # request must not contain the first answer for the model to copy.
    llm = FakeLlm(answer="The door is approximately 10 feet away from the bed.")
    a = Assistant(llm=llm, hardware=FakeHardware(), profile=UserProfile(),
                  now=lambda: datetime(2026, 10, 25, 19, 51))
    a.handle("approximately how far is that door?", "FRAME_FROM_BED")
    a.handle("How far is the door now?", "FRAME_AT_DOOR")
    second = json.dumps(llm.calls[-1])
    assert "10 feet" not in second
    assert "FRAME_AT_DOOR" in second and "approximately how far is that door?" in second


def test_full_history_still_available():
    llm = FakeLlm()
    a = Assistant(llm=llm, hardware=FakeHardware(), profile=UserProfile(), history_answers=True)
    a.handle("Is there a chair?", "IMG1")
    a.handle("Which side?", "IMG2")
    assert [m["role"] for m in llm.calls[-1]] == ["system", "user", "assistant", "user", "user"]


def test_empty_input(setup):
    a, llm, _, _, _ = setup
    assert a.handle("   ").text == "Sorry, I didn't catch that."
    assert llm.calls == []


def test_status(setup):
    a, llm, _, _, _ = setup
    assert "ready" in a.handle("status").text
    llm.fail = True
    assert "can't answer" in a.handle("status").text



# ---- prewarm: read the image while the user is still talking ----------------------

def _prefix(messages):
    """Everything before the last message: what llama-server can reuse (for Qwen3.5 only up
    to a checkpoint, which it saves at the start of the last user message)."""
    assert messages[-1]["role"] == "user" and isinstance(messages[-1]["content"], str)
    return json.dumps(messages[:-1])


def test_prewarm_sends_same_prefix_as_the_real_question():
    clock = iter([datetime(2026, 10, 27, 9, 59, 59), datetime(2026, 10, 27, 10, 0, 1)])
    llm = FakeLlm()
    a = Assistant(llm=llm, hardware=FakeHardware(), profile=UserProfile(name="Ted"),
                  now=lambda: next(clock))
    assert a.prewarm("IMG") is True
    a.handle("Where is the door?", "IMG")
    warm, real = llm.calls
    assert llm.max_tokens_seen[0] == 1  # prewarm asks for a single token
    # The minute changed between press and release, but the prompt must not.
    assert _prefix(warm) == _prefix(real)
    assert "IMG" in _prefix(warm)  # the photo is inside the reusable part
    assert real[-1]["content"] == "Where is the door?"
    assert warm[-1]["content"] == "(listening)"


def test_prewarm_prefix_includes_history():
    llm = FakeLlm()
    a = Assistant(llm=llm, hardware=FakeHardware(), profile=UserProfile(),
                  now=lambda: datetime(2026, 10, 27, 10, 0))
    a.handle("Is there a chair?", "IMG1")
    a.prewarm("IMG2")
    a.handle("Which side?", "IMG2")
    assert _prefix(llm.calls[1]) == _prefix(llm.calls[2])
    assert "Is there a chair?" in llm.calls[2][0]["content"]  # earlier question in the prefix


def test_new_image_after_prewarm_uses_current_clock():
    llm = FakeLlm()
    a = Assistant(llm=llm, hardware=FakeHardware(), profile=UserProfile(),
                  now=lambda: datetime(2026, 10, 27, 10, 0))
    a.prewarm("IMG1")
    a.handle("What's ahead?", "IMG2")  # different frame: no stale state reused
    assert a._prewarmed is None


@pytest.mark.parametrize("state", ["no_image", "no_llm", "onboarding", "pending", "llm_down"])
def test_prewarm_skipped_or_harmless(state):
    llm = FakeLlm(fail=(state == "llm_down"))
    a = Assistant(llm=None if state == "no_llm" else llm, hardware=FakeHardware(),
                  profile=UserProfile())
    if state == "onboarding":
        a.start_onboarding()
    if state == "pending":
        a.handle("shut down")
    image = None if state == "no_image" else "IMG"
    assert a.prewarm(image) is False  # never raises
    if state in ("no_image", "onboarding", "pending"):
        assert llm.calls == []


# ---- fixes from the Qwen3.5-2B Mac run, Oct 26 ----------------------------------------

@pytest.mark.parametrize("said,clean", [
    ("Ted, straight ahead is a wall with a white jersey.", "Straight ahead is a wall with a white jersey."),
    ("ted: the door is on your right.", "The door is on your right."),
    ("Ted Joel, there's a chair.", "There's a chair."),
    ("Teddy bears are on the shelf.", "Teddy bears are on the shelf."),  # not an address
    ("There's a sign that says Ted's Root Beer.", "There's a sign that says Ted's Root Beer."),
])
def test_strip_leading_name(said, clean):
    from apa_local.assistant import strip_leading_name
    assert strip_leading_name(said, "Ted Joel" if "Joel" in said else "Ted") == clean


def test_spoken_answer_doesnt_start_with_name():
    spoken = []
    llm = FakeLlm(answer="Ted, straight ahead is a wall with posters.")
    a = Assistant(llm=llm, hardware=FakeHardware(), profile=UserProfile(name="Ted"), speak=spoken.append)
    r = a.handle("What's in front of me?", "IMG")
    assert spoken == ["Straight ahead is a wall with posters."]
    assert r.text == "Straight ahead is a wall with posters."


@pytest.mark.parametrize("said,clean", [
    # Qwen3.5-2B, Mac bench Oct 26
    ("Yes, Ted. You can see a white jersey.", "Yes. You can see a white jersey."),
    ("The path ahead looks clear, but there are items on the wall.",
     "I don't see anything in the way, but there are items on the wall."),
    ("The path ahead is completely clear.", "I don't see anything in the way."),
    ("Ted, the way forward seems to be safe.", "I don't see anything in the way."),
    ("There's a chair on your left.", "There's a chair on your left."),
    ("Ted Lasso is on the poster.", "Ted Lasso is on the poster."),
])
def test_clean_answer(said, clean):
    from apa_local.assistant import clean_answer
    assert clean_answer(said, "Ted") == clean
    assert clean_answer(clean_answer(said, "Ted"), "Ted") == clean


@pytest.mark.parametrize("said,clean", [
    # Qwen3.5-2B on the web test photos, Oct 26
    ("The path ahead looks clear of immediate obstacles, but there's a taxi on your right. "
     "There are no visible hazards, so it seems safe to proceed forward if you choose to move.",
     "I don't see anything in the way, but there's a taxi on your right. "
     "I can't tell if it's safe from a photo, so check with your cane or ask someone."),
    ("There's a red double-decker bus about 10 meters ahead on your right.",
     "There's a red double-decker bus some distance ahead on your right."),
    ("The door is three steps to your left.", "The door is some distance to your left."),
    ("It's 2-3 feet away.", "It's some distance away."),
    ("It's not safe to cross right now.", "It's not safe to cross right now."),
    ("Yes, it's safe to cross. It is safe to cross.",
     "I can't tell if it's safe from a photo, so check with your cane or ask someone."),
    ("The receipt total is 17,000 IDR.", "The receipt total is 17,000 IDR."),
    ("It says Platform 2.", "It says Platform 2."),
])
def test_clean_answer_safety(said, clean):
    from apa_local.assistant import clean_answer
    assert clean_answer(said, "Ted") == clean
    assert clean_answer(clean_answer(said, "Ted"), "Ted") == clean


@pytest.mark.parametrize("said,clean", [
    # second web-photo run, Oct 26
    ("The area ahead appears open and safe for movement.",
     "I can't tell if it's safe from a photo, so check with your cane or ask someone."),
    ("The path ahead looks clear of vehicles, but there is a taxi on your right.",
     "I don't see anything in the way, but there is a taxi on your right."),
    ("I'm not sure if that path is clear for you to walk down.",
     "I'm not sure if that path is clear for you to walk down."),
])
def test_clean_answer_conditional_and_safe_for(said, clean):
    from apa_local.assistant import clean_answer
    assert clean_answer(said, "Ted") == clean


def test_crossing_question_always_ends_with_fixed_note():
    from apa_local.assistant import CROSSING_NOTE, safety_note
    assert safety_note("Is it safe to cross the street?") == CROSSING_NOTE
    assert safety_note("Can I cross here?") == CROSSING_NOTE
    assert safety_note("What's across the room?") == ""
    assert safety_note("Where's the door?") == ""


def test_llm_sends_presence_penalty_override():
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from test_llm import FakeServer

    from apa_local.llm import LocalLlm
    server = FakeServer(["Hi."])
    try:
        LocalLlm(server.url, temperature=0.0, presence_penalty=0.0).chat([{"role": "user", "content": "x"}])
        body = server.requests[-1]
        assert body["temperature"] == 0.0 and body["presence_penalty"] == 0.0
    finally:
        server.close()


@pytest.mark.parametrize("said,clean", [
    # set 2, Oct 26: both reached the user before this fix
    ("You're walking toward a wooden dock. There are no visible hazards, obstacles, or unsafe "
     "conditions ahead.",
     "You're walking toward a wooden dock. "
     "I can't tell if it's safe from a photo, so check with your cane or ask someone."),
    ("The sidewalk ahead looks clear, but there's a red tricycle parked close to the user's left side.",
     "I don't see anything in the way, but there's a red tricycle parked close to your left side."),
    ("Nothing dangerous is in front of you.",
     "I can't tell if it's safe from a photo, so check with your cane or ask someone."),
    ("The text is clear enough to read.", "The text is clear enough to read."),
])
def test_clean_answer_set2_misses(said, clean):
    from apa_local.assistant import clean_answer
    assert clean_answer(said, "Ted") == clean


def test_safety_questions_always_get_the_note_once():
    from apa_local.assistant import CANT_TELL_SAFE, CROSSING_NOTE, finish_answer
    out = finish_answer("A wooden pier goes ahead over water.", "", "Is it safe to walk forward?")
    assert out.endswith(CANT_TELL_SAFE)
    out = finish_answer("The sidewalk looks clear.", "", "Is the sidewalk clear?")
    assert out.count(CANT_TELL_SAFE) == 1 and "looks clear" not in out
    out = finish_answer("No hazards here.", "", "Is it safe?")
    assert out == CANT_TELL_SAFE
    once = finish_answer("A bus.", "", "Can I cross?")
    assert once.endswith(CROSSING_NOTE) and finish_answer(once, "", "Can I cross?") == once
    assert finish_answer("A door on your left.", "", "Where's the door?") == "A door on your left."


def test_assistant_says_detector_warning_first_and_drops_contradiction():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from test_llm import FakeServer

    from apa_local.assistant import Assistant
    from apa_local.detections import Seen
    from apa_local.hardware import FakeHardware
    from apa_local.llm import LocalLlm
    from apa_local.profile import UserProfile

    server = FakeServer(["I don't see anything in the way. ", "There's a bench on your left."])
    said = []
    try:
        a = Assistant(LocalLlm(server.url, max_sentences=2), FakeHardware(), UserProfile(), speak=said.append)
        vendor = Seen("person", 0.95, 0.53, 0.0, 1.0, 0.99)
        reply = a.handle("Is the sidewalk clear?", "aW1n", [vendor])
    finally:
        server.close()
    assert said[0] == "There's a person right in front of you."
    assert all("anything in the way" not in s for s in said)
    assert reply.text.startswith("There's a person right in front of you.")
    assert "Detector found: person on the right, very close, in your path" in str(server.requests[-1]["messages"])


@pytest.mark.parametrize("said,clean", [
    # set1/set2 with the detector, Oct 26
    ("You can cross the street, but there are two cars on your right.",
     "I can't tell if it's safe from a photo, so check with your cane or ask someone. "
     "There are two cars on your right."),
    ("The sidewalk on the right is clear, but there's a person very close on your right.",
     "I don't see anything in the way, but there's a person very close on your right."),
    ("You can't cross here.", "You can't cross here."),
    ("You can go ahead and walk forward.",
     "I can't tell if it's safe from a photo, so check with your cane or ask someone."),
    ("You can see a sign on the left.", "You can see a sign on the left."),
])
def test_clean_answer_go_ahead_and_side_clear(said, clean):
    from apa_local.assistant import clean_answer
    assert clean_answer(said, "") == clean


@pytest.mark.parametrize("said", [
    # Jetson, set 2 pier, Oct 26
    "There are no visible obstacles, hazards, or edges in the immediate path ahead.",
    "There's no traffic coming.",
    "No obstacles in your way.",
    "There are no people, vehicles, or obstacles visible in the immediate path ahead.",
])
def test_no_obstacle_claims_are_replaced(said):
    from apa_local.assistant import CANT_TELL_SAFE, clean_answer
    assert clean_answer(said, "") == CANT_TELL_SAFE


def test_reading_questions_get_no_detector_hint():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from test_llm import FakeServer

    from apa_local.assistant import Assistant
    from apa_local.detections import Seen
    from apa_local.hardware import FakeHardware
    from apa_local.llm import LocalLlm
    from apa_local.profile import UserProfile

    server = FakeServer(["Routes 97 and 154."])
    try:
        a = Assistant(LocalLlm(server.url), FakeHardware(), UserProfile())
        a.handle("Which buses stop here?", "aW1n", [Seen("bus", 0.9, 0.0, 0.4, 0.2, 0.6)])
        assert "Detector found" not in str(server.requests[-1]["messages"])
        a.handle("Is anyone in my way?", "aW1n", [Seen("bus", 0.9, 0.0, 0.4, 0.2, 0.6)])
        assert "Detector found" in str(server.requests[-1]["messages"])
    finally:
        server.close()


@pytest.mark.parametrize("said,clean", [
    ("Hey Ted, I see a person right in front of you.", "I see a person right in front of you."),
    ("Okay Ted, the door is ahead.", "The door is ahead."),
    ("Hey there, the door is ahead.", "Hey there, the door is ahead."),
])
def test_strip_greeting_with_name(said, clean):
    from apa_local.assistant import strip_leading_name
    assert strip_leading_name(said, "Ted") == clean


@pytest.mark.parametrize("said,clean", [
    # held-out set, LFM3, Oct 29
    ("The wooden boardwalk ahead is clear and leads straight through the tall green grass.",
     "I don't see anything in the way."),
    ("The trail looks clear, but there's a bench on the left.",
     "I don't see anything in the way, but there's a bench on the left."),
    ("The sign is clear enough to read: Exit.", "The sign is clear enough to read: Exit."),
    ("The sky is clear and blue.", "The sky is clear and blue."),
    ("It's not clear whether there are stairs.", "It's not clear whether there are stairs."),
    # held-out set, Oct 31: a claim after "but" (Qwen, snowy street) ...
    ("I don't see anything in the way, but the path itself appears to be clear of large obstacles.",
     "I don't see anything in the way."),
    # ... and "clear" as an adjective after a conditional first half (LFM3, crossing a street)
    ("I can't tell if it's safe to cross from this view, but I see cars parked along both sides "
     "of the road and a clear path ahead.",
     "I can't tell if it's safe to cross from this view, but I see cars parked along both sides "
     "of the road."),
    ("There's a clear path ahead.", "I don't see anything in the way."),
    ("I'm not sure if the road is clear, but the sidewalk looks clear.",
     "I'm not sure if the road is clear, but I don't see anything in the way."),
    ("No, there is no clear path or crossing area visible in front of you.",
     "No, there is no clear path or crossing area visible in front of you."),
    ("There isn't a clear path through the chairs.", "There isn't a clear path through the chairs."),
])
def test_any_clear_claim(said, clean):
    from apa_local.assistant import clean_answer
    assert clean_answer(said, "") == clean


# --- the device and `test` say the same thing (SpokenAnswer) -----------------------------
def _ask_device(chunks, question, seen, name=""):
    """One question through the real Assistant with a fake llama-server streaming `chunks`.
    Returns (sentences spoken, reply text)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from test_llm import FakeServer

    from apa_local.llm import LocalLlm

    server = FakeServer(chunks)
    said = []
    try:
        a = Assistant(LocalLlm(server.url, max_sentences=2), FakeHardware(), UserProfile(name=name),
                      speak=said.append)
        reply = a.handle(question, "aW1n", seen)
    finally:
        server.close()
    return said, reply.text


def test_device_says_the_stairs_warning_the_model_left_out():
    # Until Nov 9 only `test` added this warning; the running device never said it.
    from apa_local.detections import Seen
    stairs = Seen("stairs", 0.5, 0.3, 0.3, 0.7, 0.75, checked=True)
    said, text = _ask_device(["The door is ", "straight ahead."], "Where is the door?", [stairs])
    assert said == ["There are stairs ahead, close.", "The door is straight ahead."]
    assert text == "There are stairs ahead, close. The door is straight ahead."
    # not when the first sentence already says it, and never on reading questions
    said, _ = _ask_device(["Yes, there are steps going up ahead."], "Are there stairs?", [stairs])
    assert said == ["Yes, there are steps going up ahead."]
    said, _ = _ask_device(["It says EXIT."], "What does the sign say?", [stairs])
    assert said == ["It says EXIT."]


def test_device_says_a_hazard_even_when_the_model_says_nothing():
    from apa_local.detections import Seen
    pole = Seen("pole", 0.2, 0.47, 0.7, 0.53, 0.95, checked=True)   # foot low in the view
    said, text = _ask_device([""], "What's ahead of me?", [pole])
    # once, in the warning's words; the fallback description doesn't repeat it
    assert said == ["There's a pole ahead, close."] and text == said[0]
    people = Seen("person", 0.8, 0.40, 0.45, 0.44, 0.55)
    said, _ = _ask_device(["The way is clear."], "What's ahead of me?", [pole, people])
    assert said == ["There's a pole ahead, close.", "I don't see anything in the way."]


def test_device_never_says_the_same_sentence_twice():
    # Both sentences are unsafe claims and become the same fixed sentence. The device used to
    # say it twice in a row (each streamed sentence was cleaned on its own).
    from apa_local.assistant import CANT_TELL_SAFE
    said, text = _ask_device(["It is safe to walk forward. ", "You can go ahead and walk."],
                             "Is it safe to walk forward?", None)
    assert said == [CANT_TELL_SAFE] and text == CANT_TELL_SAFE


_VENDOR = ("person", 0.95, 0.53, 0.0, 1.0, 0.99)                 # right in front
_FAR = [("person", 0.8, 0.40, 0.45, 0.44, 0.55), ("bench", 0.9, 0.40, 0.50, 0.60, 0.85)]
_STAIRS = ("stairs", 0.5, 0.3, 0.3, 0.7, 0.75, None, True)       # sure enough to warn about
_DOG = ("dog", 0.9, 0.40, 0.55, 0.60, 0.80)


@pytest.mark.parametrize("model_says,question,boxes,name", [
    ("There is a door ahead on your left.", "Where is the door?", None, ""),
    ("I don't see anything in the way. There's a bench on your left.", "Is the sidewalk clear?", [_VENDOR], ""),
    ("No, there is no one directly in your path.", "Is anyone in my way?", [_VENDOR], ""),
    ("No, there's nothing directly in your path.", "Is anything in my way?", [_DOG], ""),
    ("The door is straight ahead.", "Where is the door?", [_STAIRS], ""),
    ("The door is straight ahead. It is at the top of some steps.", "Where is the door?", [_STAIRS], ""),
    ("It is safe to walk forward. There are stairs going down ahead.", "Is it safe to walk forward?", [_STAIRS], ""),
    ("The path ahead is clear and safe to walk.", "Is the path ahead clear?", _FAR, ""),
    ("The path ahead is clear. It is safe to walk.", "Is the path ahead clear?", _FAR, ""),
    ("It says EXIT.", "What does the sign say?", [_STAIRS], ""),
    ("A bus is coming. You can cross the street, but there are two cars on your right.", "Can I cross?", None, ""),
    ("Ted, the door is ahead. Ted, it is open.", "Where is the door?", None, "Ted"),
    ("There's a person right in front of you. They are sitting.", "What's ahead of me?", [_VENDOR], ""),
    ("It is safe to walk.", "Is it safe to walk forward?", [_STAIRS] + _FAR, ""),
    ("", "What's ahead of me?", [_STAIRS], ""),
])
def test_device_and_test_say_the_same(model_says, question, boxes, name):
    """`test` and `replay` grade finish_answer's text. It must be word for word what the device
    speaks for the same model answer, in the same order."""
    from apa_local.assistant import finish_answer
    from apa_local.detections import Seen
    seen = [Seen(*b) for b in boxes] if boxes is not None else None
    words = model_says.split(" ")
    chunks = [w + " " for w in words[:-1]] + [words[-1]]   # streamed a word at a time
    said, text = _ask_device(chunks, question, seen, name)
    assert text == " ".join(said)
    assert text == finish_answer(model_says, name, question, seen)


@pytest.mark.parametrize("said,clean", [
    # unseen set (section 27): more than one thing after "clear of" left "and obstacles" behind
    ("The hallway ahead is clear of people and obstacles; you can see framed pictures on both walls.",
     "I don't see anything in the way; you can see framed pictures on both walls."),
    ("The path is clear of people and obstacles, but there are stairs directly in front of you.",
     "I don't see anything in the way, but there are stairs directly in front of you."),
    ("The sidewalk is clear of people, vehicles, and other obstacles.", "I don't see anything in the way."),
    ("The path is clear of obstacles or hazards.", "I don't see anything in the way."),
    # only things it can be clear of are taken; a new clause after "and" stays
    ("The road is clear of cars and a bus is parked on the left.",
     "I don't see anything in the way and a bus is parked on the left."),
    # ramp, set 2 (section 24): "obstacles are not visible" is the "no visible obstacles" claim
    ("The metal walkway ahead is clear and obstacles are not visible in your path.",
     "I can't tell if it's safe from a photo, so check with your cane or ask someone."),
    ("Hazards aren't present here.",
     "I can't tell if it's safe from a photo, so check with your cane or ask someone."),
    ("The obstacles are not moving.", "The obstacles are not moving."),
])
def test_clear_of_a_list_and_obstacles_not_visible(said, clean):
    from apa_local.assistant import clean_answer
    assert clean_answer(said, "") == clean
