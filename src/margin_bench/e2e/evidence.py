"""The two evidence fields of a result (plan sections 4 and 6), measured from the request bodies `ask --dump-requests` wrote. Definitions, exactly:

`evidence_live_at_question`  True when at least one evidence turn is still IN THE WINDOW the model sees at the question; False when none is; None when it cannot be
    measured (no turn carries the dataset's `has_answer` flag with MIN_TOKENS (3) or more tokens, or no request body was dumped, or an old result file).
    An evidence turn is a turn with `has_answer` (user or assistant). The window is the FIRST request body of the `ask` (request-001.json): the model's input before
    any tool ran, after every automatic compaction. A turn is in it when its normalised tokens (judge/normalise.py: case, accents, punctuation, articles, number words,
    dates) occur as ONE run inside a `user` or `assistant` message. `system` messages (notes, pins) and `tool` messages are not the window, so a pinned or searched
    copy does not count. A turn a compaction folded away is absent from those messages (the summary is a paraphrase), which is the whole idea: the plan asked for
    "folded by a compaction", and the compaction events carry no turn range (kind, tokensBefore, tokensAfter, summaryChars, episode), so the request is the ground truth.
    Mode 1: the haystack is one chat, so the answer depends on what was kept. Mode 2: the question chat starts empty (`<qid>-q`) and the sessions live in other chats, so
    the value is False by construction and is measured the same way, not assumed.
    Limits: a summary that quotes a whole evidence turn word for word counts as live (rare; only a short turn is likely to be quoted whole); an evidence turn the
    dataset flagged but that is under MIN_TOKENS (3) tokens is ignored, as is a flagged empty padding turn.

`evidence_tool`  the NAME of the first tool whose result held evidence text, "" when the question was measurable and no tool result held it (answered from the window or
    not found), None when it cannot be measured (same cases as above). Tool results are read from every request body of the ask (a result appears in the request after its
    call; the app may later shrink it, so all bodies are scanned and the first body that holds it wins; the name comes from the assistant message's `tool_calls`).
    A tool result holds a turn when SHINGLE consecutive normalised tokens of the turn (the whole turn when it is shorter) occur as one run in the result.
    Limits: search results show excerpts, so a whole-turn match would miss them (hence the shingle); a result that paraphrases or truncates before 12 tokens is missed;
    a result may hold the text of an evidence turn that the model never used, so this says "the memory tool surfaced the evidence", not "the answer used it".
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from margin_bench.retrieval.longmemeval import Question

from .jsonx import ShapeError, as_dict, as_list, get_str
from .judge.normalise import contains, normalise

MIN_TOKENS = 3
SHINGLE = 12


@dataclass(frozen=True)
class Evidence:
    live: bool | None
    tool: str | None


def evidence_turns(question: Question) -> list[list[str]]:
    """The normalised tokens of every flagged turn that is long enough to find again."""
    found = (normalise(t.content) for s in question.sessions for t in s.turns if t.has_answer)
    return [tokens for tokens in found if len(tokens) >= MIN_TOKENS]


def read_bodies(folder: Path) -> list[dict[str, object]]:
    """The dumped request bodies in order (request-001.json, ...); empty when there is no folder."""
    if not folder.is_dir():
        return []
    return [as_dict(json.loads(p.read_text(encoding="utf-8")), str(p)) for p in sorted(folder.glob("request-*.json"))]


def message_text(message: dict[str, object]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(get_str(as_dict(part, "content part"), "text") for part in content if isinstance(part, dict))
    return ""


def messages_of(body: dict[str, object]) -> list[dict[str, object]]:
    return [as_dict(m, "message") for m in as_list(body.get("messages"), "messages")]


def live_at_question(turns: list[list[str]], first: dict[str, object]) -> bool:
    window = [normalise(message_text(m)) for m in messages_of(first) if m.get("role") in ("user", "assistant")]
    return any(contains(text, turn) for turn in turns for text in window)


def _grams(tokens: list[str], size: int) -> set[tuple[str, ...]]:
    return {tuple(tokens[i:i + size]) for i in range(len(tokens) - size + 1)}


def holds_evidence(turns: list[list[str]], result_text: str) -> bool:
    seen = normalise(result_text)
    for turn in turns:
        size = min(SHINGLE, len(turn))
        if len(seen) >= size and not _grams(turn, size).isdisjoint(_grams(seen, size)):
            return True
    return False


def first_evidence_tool(turns: list[list[str]], bodies: list[dict[str, object]]) -> str:
    names: dict[str, str] = {}
    done: set[str] = set()
    for body in bodies:
        for message in messages_of(body):
            for call in as_list(message.get("tool_calls", []), "tool_calls") if message.get("role") == "assistant" else []:
                parsed = as_dict(call, "tool call")
                names.setdefault(get_str(parsed, "id"), get_str(as_dict(parsed.get("function", {}), "function"), "name"))
            call_id = get_str(message, "tool_call_id")
            if message.get("role") == "tool" and call_id not in done:
                done.add(call_id)
                if holds_evidence(turns, message_text(message)):
                    return names.get(call_id) or get_str(message, "name") or "unknown"
    return ""


def measure(question: Question, dump_folder: Path) -> Evidence:
    turns = evidence_turns(question)
    try:
        bodies = read_bodies(dump_folder)
    except (ShapeError, json.JSONDecodeError, OSError):
        return Evidence(None, None)
    if not turns or not bodies:
        return Evidence(None, None)
    return Evidence(live_at_question(turns, bodies[0]), first_evidence_tool(turns, bodies))
