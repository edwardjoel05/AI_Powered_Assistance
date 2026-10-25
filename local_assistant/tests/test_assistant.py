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

    def health(self):
        return not self.fail

    def chat(self, messages, on_sentence=None, max_tokens=None):
        self.calls.append(messages)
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
    assert "IMG" in str(llm.calls[0][-1])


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
    a.handle("Is the hallway clear?")
    assert "academic buildings" in llm.calls[-1][0]["content"]


def test_follow_up_uses_history(setup):
    a, llm, _, _, _ = setup
    a.handle("Is there a chair?", "IMG1")
    a.handle("Which side?", "IMG2")
    roles = [m["role"] for m in llm.calls[-1]]
    assert roles == ["system", "user", "assistant", "user"]


def test_empty_input(setup):
    a, llm, _, _, _ = setup
    assert a.handle("   ").text == "Sorry, I didn't catch that."
    assert llm.calls == []


def test_status(setup):
    a, llm, _, _, _ = setup
    assert "ready" in a.handle("status").text
    llm.fail = True
    assert "can't answer" in a.handle("status").text
