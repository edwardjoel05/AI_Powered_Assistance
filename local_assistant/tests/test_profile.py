import json

import pytest

from apa_local.profile import (Onboarding, UserProfile, clean_answer, extract_name, normalize_note,
                               profile_needs_redo)


def test_save_and_load_roundtrip(tmp_path):
    p = UserProfile(name="Ted", occupation="student")
    p.add_note("my keys are on the desk", 20)
    path = tmp_path / "sub" / "profile.json"
    p.save(path)
    loaded = UserProfile.load(path)
    assert loaded.name == "Ted"
    assert loaded.notes[0].text == "the user's keys are on the desk"


def test_corrupt_or_missing_file_gives_empty_profile(tmp_path):
    assert UserProfile.load(tmp_path / "missing.json").name == ""
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert UserProfile.load(bad).notes == []


def test_unknown_keys_in_file_are_ignored(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"name": "An", "future_field": 1, "notes": [{"text": "x", "created": "t"}]}))
    p = UserProfile.load(path)
    assert p.name == "An" and p.notes[0].text == "x"


def test_notes_dedupe_and_cap():
    p = UserProfile()
    for i in range(30):
        p.add_note(f"fact {i}", 5)
    p.add_note("fact 29", 5)
    texts = [n.text for n in p.notes]
    assert texts == ["fact 25", "fact 26", "fact 27", "fact 28", "fact 29"]
    assert p.notes[-1].text == "fact 29"


def test_forget_matches_all_words():
    p = UserProfile()
    p.add_note("my office is room 210", 20)
    p.add_note("the cafeteria closes at 8", 20)
    assert p.forget("office") == ["the user's office is room 210"]
    assert p.forget("nothing like this") == []
    assert len(p.notes) == 1


def test_prompt_lines_are_capped_and_newest_first():
    p = UserProfile(name="Ted", occupation="engineering student")
    for i in range(50):
        p.add_note(f"note number {i} " + "x" * 40, 50)
    lines = p.prompt_lines(max_chars=400)
    assert sum(len(line) + 1 for line in lines) <= 400 + len("Things the user asked you to remember:") + 1
    assert "note number 49" in "\n".join(lines)
    assert "note number 0 " not in "\n".join(lines)


def test_normalize_note_perspective():
    assert normalize_note("that I'm allergic to peanuts.") == "the user is allergic to peanuts"
    assert normalize_note("my locker is 12") == "the user's locker is 12"


def test_clean_answer():
    assert clean_answer("name", "my name is ted joel.") == "Ted Joel"
    assert clean_answer("name", "I'm Ted") == "Ted"
    assert clean_answer("occupation", "I'm a computer engineering student") == "computer engineering student"
    assert clean_answer("environment", "mostly academic buildings on campus") == "academic buildings on campus"


@pytest.mark.parametrize("said,name", [
    ("Hello, Can", ""),                      # what actually got saved in the first Mac session
    ("Hello, can you hear me?", ""),
    ("Hello, my name is Ted", "Ted"),
    ("Um, it's An Phan.", "An Phan"),
    ("ted.", "Ted"),
    ("Anthony", "Anthony"),
    ("My name's Anthony, thanks", "Anthony"),
    ("Testing testing", ""),
])
def test_extract_name(said, name):
    assert extract_name(said) == name


@pytest.mark.parametrize("field,said,value", [
    ("environment", "well, i'm in my room right now", "their room"),
    ("environment", "Um, mostly in academic buildings", "academic buildings"),
    ("environment", "I will use you in my room.", "their room"),   # Mac session, Oct 25
    ("environment", "I'll use it around campus", "campus"),
    ("occupation", "Yeah, I'm a computer engineering student", "computer engineering student"),
    ("occupation", "Um, I study computer engineering", "computer engineering"),
    ("preferences", "Okay, please keep it short", "keep it short"),
])
def test_filler_stripped(field, said, value):
    assert clean_answer(field, said) == value


def test_onboarding_flow():
    p = UserProfile()
    ob = Onboarding(p)
    assert "name" in ob.first_question().lower()
    assert ob.answer("My name is Ted") == "I heard Ted. Is that right?"
    ob.answer("yes")
    ob.answer("I'm a student")
    ob.answer("campus buildings")
    final = ob.answer("skip")
    assert ob.done and p.onboarded
    assert p.name == "Ted" and p.occupation == "student" and p.environment == "campus buildings"
    assert p.preferences == ""
    assert "Ted" in final


def test_onboarding_cancel_keeps_answers():
    p = UserProfile()
    ob = Onboarding(p)
    ob.answer("Ted")
    ob.answer("yes")
    reply = ob.answer("cancel")
    assert ob.done and p.name == "Ted" and "stopped" in reply


def test_summary():
    assert "don't know" in UserProfile().summary()
    p = UserProfile(name="Ted")
    p.add_note("my office is room 210", 20)
    s = p.summary()
    assert "Ted" in s and "1 thing" in s


def test_notes_read_back_in_second_person():
    from apa_local.profile import to_second_person
    assert to_second_person("the user's locker is 12") == "your locker is 12"
    assert to_second_person("the user is allergic to peanuts") == "you are allergic to peanuts"
    p = UserProfile(occupation="student")
    p.add_note("my locker is 12", 20)
    s = p.summary()
    assert "your locker is 12" in s and "Your occupation is student." in s


def test_name_confirmation_retries():
    p = UserProfile()
    ob = Onboarding(p)
    assert "didn't get your name" in ob.answer("Hello, can you hear me?")
    assert ob.answer("I'm Ted") == "I heard Ted. Is that right?"
    assert "What should I call you" in ob.answer("no")
    assert p.name == ""
    assert ob.answer("Tedd") == "I heard Tedd. Is that right?"
    assert ob.answer("No, it's Ted") == "I heard Ted. Is that right?"
    assert "What do you do" in ob.answer("yeah")
    assert p.name == "Ted"


def test_name_can_be_skipped():
    p = UserProfile()
    ob = Onboarding(p)
    assert "What do you do" in ob.answer("skip")
    assert p.name == ""


def test_noise_answer_is_reasked_not_saved():
    p = UserProfile()
    ob = Onboarding(p)
    ob.answer("Ted")
    ob.answer("yes")
    assert ob.answer("[MUSIC PLAYING]").startswith("Sorry, I didn't catch that. What do you do")
    assert p.occupation == ""
    assert "Where will you usually" in ob.answer("I'm a student")
    assert p.occupation == "student"
    ob.answer("[M")  # first bad answer: asked again
    assert "Anything about how" in ob.answer("")  # second bad answer: move on, store nothing
    assert p.environment == ""


def test_profiles_from_the_mac_sessions_need_redo():
    assert profile_needs_redo(UserProfile(name="Turn", occupation="[MUSIC PLAYING]",
                                          environment="[M", onboarded=True))
    assert profile_needs_redo(UserProfile(name="Hello, Can", occupation="student", onboarded=True))
    assert not profile_needs_redo(UserProfile(name="Ted", occupation="student",
                                              environment="their room", onboarded=True))
    assert not profile_needs_redo(UserProfile())  # never set up: normal onboarding instead
