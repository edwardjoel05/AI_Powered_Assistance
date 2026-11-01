import pytest

from apa_local.commands import Kind, parse


@pytest.mark.parametrize("text,kind,arg", [
    ("Volume up", Kind.VOLUME_UP, None),
    ("Hey, can you turn the volume up please?", Kind.VOLUME_UP, None),
    ("louder", Kind.VOLUME_UP, None),
    ("Turn it down.", Kind.VOLUME_DOWN, None),
    ("quieter please", Kind.VOLUME_DOWN, None),
    ("Set the volume to 50%", Kind.VOLUME_SET, 50),
    ("set volume to fifty", Kind.VOLUME_SET, 50),
    ("volume 80 percent", Kind.VOLUME_SET, 80),
    ("Set volume to 250", Kind.VOLUME_SET, 100),
    ("set volume to max", Kind.VOLUME_SET, 100),
    ("What's the volume?", Kind.VOLUME_GET, None),
    ("Mute.", Kind.MUTE, None),
    ("unmute", Kind.UNMUTE, None),
    ("What's my battery?", Kind.BATTERY, None),
    ("How much battery is left?", Kind.BATTERY, None),
    ("battery", Kind.BATTERY, None),
    ("What time is it?", Kind.TIME, None),
    ("Shut down.", Kind.SHUTDOWN, None),
    ("turn yourself off", Kind.SHUTDOWN, None),
    ("restart", Kind.REBOOT, None),
    ("Repeat that.", Kind.REPEAT, None),
    ("say that again", Kind.REPEAT, None),
    ("stop", Kind.STOP, None),
    ("forget it", Kind.STOP, None),
    ("Remember that my office is room 210.", Kind.REMEMBER, "my office is room 210."),
    ("forget about the office", Kind.FORGET, "the office"),
    ("Forget everything", Kind.FORGET_ALL, None),
    ("What do you know about me?", Kind.WHAT_DO_YOU_KNOW, None),
    ("Set up my profile", Kind.ONBOARD, None),
    ("what can you do", Kind.HELP, None),
])
def test_commands(text, kind, arg):
    cmd = parse(text)
    assert cmd is not None, text
    assert cmd.kind is kind
    if arg is not None:
        assert cmd.arg == arg


@pytest.mark.parametrize("text", [
    "What's in front of me?",
    "Is there a door on my left?",
    "Describe the room",
    "Remember where the door was?",       # a question, not a note
    "Can you read the sign on the wall?",
    "Is it loud in here?",
    "How do I get to the stairs?",
    "Is the battery of my phone on the table?",
    "",
    "   ",
])
def test_questions_go_to_llm(text):
    assert parse(text) is None


def test_remember_keeps_original_casing():
    cmd = parse("remember that Dr. Wang's office is in CEER 210")
    assert cmd.kind is Kind.REMEMBER
    assert cmd.arg == "Dr. Wang's office is in CEER 210"
