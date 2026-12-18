"""Helpers shared by the offline tests of the adapter: fixture paths, the scripted model's script, the compaction fixture, the margin-cli path."""

from __future__ import annotations

import json
import os
from pathlib import Path

from margin_bench.retrieval.longmemeval import Question, parse

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parents[2] / "tests" / "fixtures"  # a source checkout (`uv sync` installs the package editable); the test data is not shipped in the package
TINY = FIXTURES / "lme_tiny.json"
ORDER = FIXTURES / "e2e" / "lme_order.json"
GOLDEN = FIXTURES / "e2e" / "golden"

# The scripted answers: each question is answered by one search_chats call, then the text.
SCRIPT: dict[str, object] = {
    "summary": "The user and the assistant talked about several unrelated things.",
    "questions": {
        "Where do I live now?": [["tool", "search_chats", json.dumps({"query": "live"})], ["say", "Lisbon"]],
        "Which two cities did I visit in 2023?": [["tool", "search_chats", json.dumps({"query": "cities"})], ["say", "Porto and Faro"]],
        "What did I say first?": [["say", "Early one."]],
        "What is the first note?": [["say", "Note zero."]],
    },
}


def write_script(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "script.json"
    path.write_text(json.dumps(SCRIPT), encoding="utf-8")
    return path


def load_questions(path: Path) -> dict[str, Question]:
    return {q.id: q for q in parse(path.read_text(encoding="utf-8"))}


def margin_cli() -> Path | None:
    """`MARGIN_CLI=<margin checkout>/ui/apps/margin-cli/dist/bin.js` (the stack tests need a built CLI); None when unset or not built."""
    value = os.environ.get("MARGIN_CLI", "")
    path = Path(value) if value else None
    return path if path is not None and path.is_file() else None


USER_CHARS = 1250  # 358 estimated tokens (ceil(1250 / 3.5)); longer than 1200 so the store's pin observer skips the message at once
ASSISTANT_CHARS = 700  # 200 estimated tokens


def _text(label: str, length: int) -> str:
    return (label + " " + "lorem ipsum dolor sit amet " * 100)[:length]


def compact_raw(sessions: int = 7) -> list[dict[str, object]]:
    """`sessions` sessions of one user turn (USER_CHARS) and one assistant turn (ASSISTANT_CHARS): the haystack whose compactions are worked out by hand in
    tests/test_stack.py. One pair is 358 + 200 = 558 estimated tokens."""
    dates = [f"2024/01/{day:02d} (Mon) 09:00" for day in range(1, sessions + 1)]
    chats = [[{"role": "user", "content": _text(f"user {n}", USER_CHARS)}, {"role": "assistant", "content": _text(f"assistant {n}", ASSISTANT_CHARS)}] for n in range(1, sessions + 1)]
    ids = [f"c{n}" for n in range(1, sessions + 1)]
    return [{"question_id": "cq", "question_type": "single-session-user", "question": "What is the first note?", "question_date": "2024/02/01 (Thu) 10:00",
            "answer": "Note zero.", "haystack_session_ids": ids, "haystack_dates": dates, "answer_session_ids": [ids[0]], "haystack_sessions": chats}]


def compact_question(sessions: int = 7) -> Question:
    return parse(json.dumps(compact_raw(sessions)))[0]


def question_of(raw: list[dict[str, object]]) -> Question:
    return parse(json.dumps(raw))[0]


def paper_question() -> Question:
    def session(sid: str, date: str, content: str, flag: bool) -> dict[str, object]:
        return {"sid": sid, "date": date, "turns": [{"role": "user", "content": content, "has_answer": flag}, {"role": "assistant", "content": "ok"}]}
    sessions = [session("a", "2024/01/02 (Tue) 09:00", "hi café", True), session("b", "2024/01/01 (Mon) 09:00", "x", True), session("c", "2024/01/03 (Wed) 09:00", "skip me", False)]
    return question_of([{"question_id": "pq", "question_type": "multi-session", "question": "Where?", "question_date": "2024/02/01 (Thu) 10:00", "answer": "A",
                         "haystack_session_ids": [s["sid"] for s in sessions], "haystack_dates": [s["date"] for s in sessions], "answer_session_ids": ["a", "b"],
                         "haystack_sessions": [s["turns"] for s in sessions]}])
