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


def test_no_image_tells_model():
    msgs, _ = build_messages("hi", None, None, [], PromptBudget(), NOW)
    assert "No camera image" in msgs[-1]["content"]


def test_profile_in_system_prompt():
    p = UserProfile(name="Ted", occupation="student")
    msgs, _ = build_messages("hi", None, p, [], PromptBudget(), NOW)
    assert "Ted" in msgs[0]["content"] and "student" in msgs[0]["content"]
    assert "Tuesday 9:05 AM" in msgs[0]["content"]


def test_history_trimmed_to_budget_oldest_first():
    history = [Turn(f"question {i} " + "q" * 400, f"answer {i} " + "a" * 400) for i in range(20)]
    budget = PromptBudget(context_tokens=2048, reply_tokens=120, image_tokens=300)
    msgs, est = build_messages("now?", "IMG", None, history, budget, NOW)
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
