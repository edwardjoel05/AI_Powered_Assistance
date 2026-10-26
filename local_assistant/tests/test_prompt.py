from datetime import datetime

from apa_local.profile import UserProfile
from apa_local.prompt import PromptBudget, Turn, build_messages, estimate_tokens

NOW = datetime(2026, 10, 27, 9, 5)


def test_image_and_question_in_last_message():
    msgs, est = build_messages("What's ahead?", "AAAA", None, [], PromptBudget(), NOW)
    assert msgs[0]["role"] == "system"
    last = msgs[-1]["content"]
    assert last[0]["type"] == "image_url" and last[0]["image_url"]["url"].startswith("data:image/jpeg;base64,AAAA")
    assert last[1]["text"] == "What's ahead?"
    assert est > 300  # includes the image estimate


def test_no_image_forbids_describing_surroundings():
    # With the camera prompt and no image, gemma-3-4b invented "a sidewalk ahead and a
    # parked car about ten steps to your right" (Mac bench, Oct 25).
    msgs, _ = build_messages("What's in front of me?", None, None, [], PromptBudget(), NOW)
    assert "cannot see anything" in msgs[0]["content"]
    assert "Never describe" in msgs[0]["content"]
    assert msgs[-1]["content"] == "What's in front of me?"
    with_image, _ = build_messages("What's in front of me?", "IMG", None, [], PromptBudget(), NOW)
    assert "cannot see anything" not in with_image[0]["content"]
    assert "Only read text you can see clearly" in with_image[0]["content"]


def test_profile_in_system_prompt():
    p = UserProfile(name="Ted", occupation="student")
    msgs, _ = build_messages("hi", None, p, [], PromptBudget(), NOW)
    assert "Ted" in msgs[0]["content"] and "student" in msgs[0]["content"]
    assert "Tuesday 9:05 AM" in msgs[0]["content"]


def test_history_trimmed_to_budget_oldest_first():
    history = [Turn(f"question {i} " + "q" * 400, f"answer {i} " + "a" * 400) for i in range(20)]
    budget = PromptBudget(context_tokens=2048, reply_tokens=120, image_tokens=300)
    msgs, est = build_messages("now?", "IMG", None, history, budget, NOW, include_answers=True)
    assert est <= budget.available
    texts = [m["content"] for m in msgs if isinstance(m["content"], str)]
    assert any("question 19" in t for t in texts)  # newest kept
    assert not any("question 0 " in t for t in texts)  # oldest dropped
    roles = [m["role"] for m in msgs]
    assert roles[0] == "system" and roles[-1] == "user"
    for a, b in zip(roles[1:-1:2], roles[2:-1:2]):
        assert (a, b) == ("user", "assistant")


def test_estimate_tokens_overestimates():
    assert estimate_tokens("a" * 400) >= 100


def test_prompt_asks_model_to_recheck_not_repeat():
    # "Are you sure?" -> "Yes, that's correct." and a repeated 10-foot door (Mac, Oct 25).
    msgs, _ = build_messages("Are you sure?", "IMG", None, [], PromptBudget(), NOW)
    sys_text = msgs[0]["content"]
    assert "look at the image again" in sys_text
    assert "not from your earlier answers" in sys_text


def test_questions_only_history_trimmed_and_in_system_prompt():
    history = [Turn(f"question {i} " + "q" * 400, f"answer {i}") for i in range(20)]
    budget = PromptBudget(context_tokens=2048, reply_tokens=120, image_tokens=300)
    msgs, est = build_messages("now?", "IMG", None, history, budget, NOW)
    assert est <= budget.available
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert "question 19" in msgs[0]["content"] and "question 0 " not in msgs[0]["content"]
    assert "answer" not in msgs[0]["content"].split("earlier questions")[1].split(":")[1]


def test_speaks_to_user_as_you():
    msgs, _ = build_messages("hi", "IMG", UserProfile(name="Ted"), [], PromptBudget(), NOW)
    assert 'Speak to the user as "you"' in msgs[0]["content"]


def test_no_image_never_claims_safe():
    # Jetson bench, Oct 25: no camera, "Is the path ahead clear?" -> "The path ahead is clear."
    msgs, _ = build_messages("Is the path ahead clear?", None, None, [], PromptBudget(), NOW)
    assert "Never say a path" in msgs[0]["content"] and "clear or safe" in msgs[0]["content"]
