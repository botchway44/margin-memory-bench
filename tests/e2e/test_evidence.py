"""`evidence_live_at_question` and `evidence_tool` against hand-worked values on the tiny fixture, in both modes (C-434, slice S3b). Request bodies are written by hand
in the shape `--dump-requests` writes (OpenAI chat bodies); no margin-cli and no model. Definitions: margin_bench/e2e/evidence.py.

Evidence turns of the tiny fixture (normalised tokens, articles dropped): q1 "I graduated with a degree in Business Administration." (7 tokens, user),
q2 "I moved to Lisbon last week." (6, user), q5 "Visit the tile museum." (3, assistant). All are at or above MIN_TOKENS = 3.
"""

from __future__ import annotations

import json
from pathlib import Path

from margin_bench.e2e import evidence
from margin_bench.e2e.testing import TINY, compact_raw, load_questions, question_of

QUESTIONS = load_questions(TINY)
Q1, Q2, Q5, Q4 = QUESTIONS["q1"], QUESTIONS["q2"], QUESTIONS["q5"], QUESTIONS["q4_abs"]
Message = dict[str, object]


def body(*messages: Message) -> Message:
    return {"model": "m", "messages": list(messages)}


def say(role: str, text: str) -> Message:
    return {"role": role, "content": text}


def call(call_id: str, name: str) -> Message:
    return {"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": "{}"}}]}


def result(call_id: str, text: str) -> Message:
    return {"role": "tool", "tool_call_id": call_id, "content": text}


def dumps(folder: Path, *bodies: Message) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for n, b in enumerate(bodies, start=1):
        (folder / f"request-{n:03d}.json").write_text(json.dumps(b), encoding="utf-8")
    return folder


def test_mode_1_evidence_kept_in_the_window_is_live_and_no_tool_was_needed(tmp_path: Path) -> None:
    first = body(say("system", "You are Margin."), say("user", "I graduated with a degree in Business Administration."), say("assistant", "Congratulations."),
                 say("user", "What degree did I graduate with?"))
    got = evidence.measure(Q1, dumps(tmp_path / "d", first))
    assert (got.live, got.tool) == (True, "")


def test_mode_1_evidence_folded_by_a_compaction_is_not_live_and_a_search_found_it(tmp_path: Path) -> None:
    """The summary paraphrases the evidence ("a business degree") and the newest pairs are all that is left; the model searched and the result quoted the turn."""
    window = [say("system", "You are Margin."), say("user", "Earlier: the user mentioned a business degree."), say("user", "Plan a pasta dinner."),
              say("assistant", "Try carbonara."), say("user", "What degree did I graduate with?")]
    first = body(*window)
    second = body(*window, call("c1", "get_datetime"), result("c1", "2024/03/01"), call("c2", "search_chats"),
                  result("c2", "chat q1-m1: ... I graduated with a degree in Business Administration. Congratulations ..."))
    got = evidence.measure(Q1, dumps(tmp_path / "d", first, second))
    assert (got.live, got.tool) == (False, "search_chats")  # get_datetime came first but held nothing


def test_a_pinned_copy_in_the_system_message_does_not_make_the_evidence_live(tmp_path: Path) -> None:
    first = body(say("system", "Pins: I moved to Lisbon last week."), say("user", "Where do I live now?"))
    assert (evidence.measure(Q2, dumps(tmp_path / "d", first)).live, evidence.measure(Q2, tmp_path / "d").tool) == (False, "")


def test_mode_2_the_question_chat_is_empty_so_the_evidence_is_never_live_and_the_first_tool_to_hold_it_is_named(tmp_path: Path) -> None:
    first = body(say("system", "You are Margin."), say("user", "Where do I live now?"))
    second = body(say("system", "You are Margin."), say("user", "Where do I live now?"), call("c1", "notebook_search"), result("c1", "nothing about housing"),
                  call("c2", "search_chats"), result("c2", "q2-s5: I moved to Lisbon last week."), call("c3", "notebook_search"), result("c3", "I moved to Lisbon last week."))
    got = evidence.measure(Q2, dumps(tmp_path / "d", first, second))
    assert (got.live, got.tool) == (False, "search_chats")  # the FIRST tool result that held it, not the last


def test_an_assistant_evidence_turn_in_the_window_counts(tmp_path: Path) -> None:
    first = body(say("user", "Any ideas for a rainy day in Lisbon?"), say("assistant", "Visit the tile museum."), say("user", "Which museum did you recommend?"))
    assert (evidence.measure(Q5, dumps(tmp_path / "d", first)).live, evidence.measure(Q5, tmp_path / "d").tool) == (True, "")


def test_text_and_part_lists_and_case_and_punctuation_are_normalised_the_judges_way(tmp_path: Path) -> None:
    first = body({"role": "user", "content": [{"type": "text", "text": "MY SISTER, is visiting!"}]}, say("user", "What is my sister's favourite colour?"))
    assert evidence.measure(Q4, dumps(tmp_path / "d", first)).live is True


def test_not_measurable_is_null_never_false(tmp_path: Path) -> None:
    assert evidence.measure(Q1, tmp_path / "missing") == evidence.Evidence(None, None)  # no dump folder (an older result, or paper-oracle)
    assert evidence.measure(Q1, dumps(tmp_path / "empty")) == evidence.Evidence(None, None)  # a folder with no request file
    raw = compact_raw(2)
    unflagged = question_of(raw)  # no turn carries has_answer
    assert evidence.measure(unflagged, dumps(tmp_path / "d", body(say("user", "hello")))) == evidence.Evidence(None, None)
    short = QUESTIONS["q3"]  # "Then a weekend in Faro." is 4 tokens and "We spent a week in Porto." 5: both are measurable
    assert evidence.measure(short, dumps(tmp_path / "d2", body(say("user", "We spent a week in Porto.")))).live is True


def test_a_tool_result_holds_a_long_turn_when_it_shows_twelve_tokens_of_it_and_not_eleven(tmp_path: Path) -> None:
    raw = compact_raw(2)
    sessions = raw[0]["haystack_sessions"]
    assert isinstance(sessions, list)
    sessions[0][0]["has_answer"] = True
    long_turn = question_of(raw)
    twelve = "lorem ipsum dolor sit amet lorem ipsum dolor sit amet lorem ipsum"  # 12 tokens run inside the turn
    eleven = "lorem ipsum dolor sit amet lorem ipsum dolor sit amet lorem"
    asked = [say("user", "What is the first note?")]
    found = evidence.measure(long_turn, dumps(tmp_path / "a", body(*asked), body(*asked, call("c", "notebook_search"), result("c", f"hit: {twelve} ..."))))
    missed = evidence.measure(long_turn, dumps(tmp_path / "b", body(*asked), body(*asked, call("c", "notebook_search"), result("c", f"hit: {eleven} ..."))))
    assert (found.live, found.tool) == (False, "notebook_search") and (missed.live, missed.tool) == (False, "")
