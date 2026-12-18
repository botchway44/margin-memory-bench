"""The judge call and the verdicts against a scripted judge server: 8 fake answers with hand-checked labels (C-434, slice S2)."""

from __future__ import annotations

import pytest

from margin_bench.e2e.judge import client
from margin_bench.e2e.judge.client import ChatJudge, JudgeError, official_label, strict_label
from margin_bench.e2e.judge.judge import JudgeInput, judge_answer
from margin_bench.e2e.judge.prompts import build_prompt
from margin_bench.e2e.judge.report import render_markdown, summarise
from margin_bench.e2e.judge_fake import ScriptedJudge

LONG_GOLD = "a long explanation about many things here today and more"
# (id, type, question, gold, response, the scripted judge's reply) -> expected (path, official, strict), worked out by hand
ANSWERS = [
    (JudgeInput("q1", "single-session-user", "Where do I live?", "Lisbon", "You live in Lisbon."), "", ("precheck", True, True)),
    (JudgeInput("q2", "multi-session", "Which cities?", "Porto and Faro", "Porto, Faro and Braga"), "No", ("model", False, False)),
    (JudgeInput("q3", "temporal-reasoning", "How many days?", "18 days", "It was 19 days."), "Yes", ("model", True, True)),
    (JudgeInput("q4", "knowledge-update", "Where did I move?", "Berlin", "From Paris to somewhere new"), "no", ("model", False, False)),
    (JudgeInput("q5", "single-session-preference", "What should I cook?", "Likes spicy vegetarian food", "Try a spicy lentil curry."), "Yes, it does.", ("model", True, True)),
    (JudgeInput("q6_abs", "single-session-user", "Pet name?", "The pet name was never given", "I don't have any information about that."), "", ("precheck", True, True)),
    (JudgeInput("q7", "single-session-assistant", "How many steps?", "seven", "It listed 7 steps."), "", ("precheck", True, True)),
    (JudgeInput("q8", "multi-session", "Explain?", LONG_GOLD, "something"), "not yes", ("model", True, False)),
]


def test_eight_answers_get_the_hand_checked_labels() -> None:
    replies = {item.response: reply for item, reply, _ in ANSWERS if reply}
    with ScriptedJudge(replies) as server:
        verdicts = [judge_answer(ChatJudge(server.url), item) for item, _, _ in ANSWERS]
        asked = len(server.requests)
    assert [(v.path, v.official, v.strict) for v in verdicts] == [expected for _, _, expected in ANSWERS]
    assert asked == 5  # the three pre-checked answers never reach the model
    summary = summarise(verdicts)
    assert (summary["decided_by_precheck"], summary["decided_by_model"]) == (3, 5)
    assert summary["official_strict_differ"] == ["q8"]
    assert summary["official_accuracy"] == 6 / 8 and summary["strict_accuracy"] == 5 / 8
    assert "3 decided by the pre-check, 5 by the model" in render_markdown(verdicts)


def test_the_request_has_the_official_settings_and_the_official_prompt() -> None:
    item = ANSWERS[2][0]
    with ScriptedJudge({}) as server:
        ChatJudge(server.url, model="qwen4").ask(build_prompt(item.question_type, item.question, item.gold, item.response, False))
        body = server.requests[0]
    assert body["temperature"] == 0 and body["max_tokens"] == 10 and body["n"] == 1
    assert body["seed"] == client.SEED == 20261217
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["stream"] is False and body["model"] == "qwen4"
    messages = body["messages"]
    assert isinstance(messages, list) and len(messages) == 1
    assert messages[0] == {"role": "user", "content": build_prompt("temporal-reasoning", "How many days?", "18 days", "It was 19 days.", False)}


def test_labels_the_official_way_and_the_strict_way() -> None:
    assert [official_label(r) for r in ("yes", "Yes.", " YES\n", "no", "not yes", "yesterday", "No, but yes")] == [True, True, True, False, True, True, True]
    assert [strict_label(r) for r in ("yes", "Yes.", " YES\n", "no", "not yes", "yesterday", "No, but yes")] == [True, True, True, False, False, False, False]


def test_audit_mode_records_a_precheck_the_model_disagrees_with() -> None:
    item = ANSWERS[0][0]
    with ScriptedJudge({item.response: "no"}) as server:
        verdict = judge_answer(ChatJudge(server.url), item, audit_precheck=True)
    assert verdict.path == "precheck" and verdict.official and verdict.audit_reply == "no" and verdict.precheck_disagrees
    assert summarise([verdict])["precheck_vs_model_disagreements"] == ["q1"]


def test_an_empty_reply_is_an_error_not_a_no() -> None:
    with ScriptedJudge({"x": "  "}) as server, pytest.raises(JudgeError):
        ChatJudge(server.url).ask("Model Response: x\n")


def test_a_dead_server_is_an_error() -> None:
    with ScriptedJudge({}) as server:
        url = server.url
    with pytest.raises(JudgeError):
        ChatJudge(url, timeout=2).ask("hello")
