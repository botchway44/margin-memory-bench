"""A LongMemEval question as the files margin-cli reads (docs/plans/longmemeval-adapter.md section 2b, 2c, 2e).

Order: sessions are fed in date order, ties broken by dataset order (a stable sort, as the paper's reader sorts them).
Time: each message is stamped `session date + k seconds`, k = its position in the session; dates are read as UTC.
No date text is ever put in a message in these arms (owner, 2026-12-18): the dates reach the model only as timestamps.

Mode 1: one chat `<qid>-m1`, one `turns.jsonl` for `ingest` (user line, assistant line, ...). A user turn with no assistant turn after it gets an
empty assistant line (ingest needs pairs); the pad is listed in `Feed.padded` so the trace says so.
Mode 2: one chat per session, all in ONE project `lme-<qid>` (the `workspace` field of `seed`), chats `<qid>-sNN` (NN = place in the date order, from 01)
and the question chat `<qid>-q`. The workaround of the plan's 2e: `seed` writes every chat EMPTY with `createdAt` = the session date, then `ingest --conv` fills
each session chat through the app's hooks.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from margin_bench.retrieval.longmemeval import Question, Session


class FeedError(ValueError):
    """The question cannot be fed as the plan says (a date that does not parse, a turn that is neither user nor assistant)."""


_DATE = re.compile(r"^(\d{4})/(\d{2})/(\d{2}) \([A-Za-z]{3}\) (\d{2}):(\d{2})$")


def parse_date_ms(text: str) -> int:
    """`2024/01/01 (Mon) 09:00` (the LongMemEval spelling, UTC) as milliseconds since the epoch."""
    found = _DATE.match(text.strip())
    if not found:
        raise FeedError(f"date not in the LongMemEval spelling 'YYYY/MM/DD (Day) HH:MM': {text!r}")
    year, month, day, hour, minute = (int(g) for g in found.groups())
    try:
        moment = datetime(year, month, day, hour, minute, tzinfo=UTC)
    except ValueError as error:
        raise FeedError(f"date out of range: {text!r}") from error
    return int(moment.timestamp()) * 1000


def in_date_order(sessions: tuple[Session, ...]) -> list[Session]:
    """Oldest first; two sessions at the same time keep the dataset order (sorted() is stable)."""
    return sorted(sessions, key=lambda s: parse_date_ms(s.date))


@dataclass(frozen=True)
class Line:
    role: str
    content: str
    timestamp: int
    has_answer: bool = False  # the dataset's evidence flag on this turn (S3 reads it to say whether the evidence is still inside a window)


@dataclass(frozen=True)
class Feed:
    """What one question writes to disk. `files` maps a relative path to its text; `ingests` lists the `ingest` calls in order as (chat id, file)."""

    mode: int
    question_chat: str
    files: dict[str, str]
    ingests: tuple[tuple[str, str], ...]
    seed_file: str | None
    padded: tuple[str, ...] = field(default=())  # "<session id> turn <k>": a user turn that got an empty assistant line; "... (empty user line added)": an assistant turn that got an empty user line before it

    def write(self, folder: Path) -> None:
        for name, text in self.files.items():
            target = folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")


def _lines(session: Session, padded: list[str]) -> list[Line]:
    """The session's turns as (role, content, timestamp) lines in user/assistant pairs, stamped date + k seconds."""
    start = parse_date_ms(session.date)
    out: list[Line] = []
    for k, turn in enumerate(session.turns):
        if turn.role not in ("user", "assistant"):
            raise FeedError(f"session {session.id} turn {k}: role must be user or assistant, got {turn.role!r}")
        stamp = start + k * 1000
        previous = out[-1].role if out else "assistant"
        if turn.role == "user" and previous == "user":
            out.append(Line("assistant", "", out[-1].timestamp + 500))
            padded.append(f"{session.id} turn {k - 1}")
        if turn.role == "assistant" and previous == "assistant":  # a greeting that opens the session (8% of S), or two replies in a row: ingest reads pairs
            out.append(Line("user", "", stamp - 500))
            padded.append(f"{session.id} turn {k} (empty user line added)")
        out.append(Line(turn.role, turn.content, stamp, turn.has_answer))
    if out and out[-1].role == "user":
        out.append(Line("assistant", "", out[-1].timestamp + 500))
        padded.append(f"{session.id} turn {len(session.turns) - 1}")
    return out


def _jsonl(rows: list[dict[str, object]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def _turn_rows(lines: list[Line]) -> list[dict[str, object]]:
    return [{"role": line.role, "content": line.content, "timestamp": line.timestamp} for line in lines]


def mode1_lines(question: Question) -> tuple[list[Line], list[str]]:
    """Every turn of the haystack as one run of user/assistant lines in date order, and the list of padded turns."""
    padded: list[str] = []
    lines: list[Line] = []
    for session in in_date_order(question.sessions):
        lines.extend(_lines(session, padded))
    return lines, padded


def mode1(question: Question) -> Feed:
    lines, padded = mode1_lines(question)
    chat = f"{question.id}-m1"
    return Feed(1, chat, {"turns.jsonl": _jsonl(_turn_rows(lines))}, ((chat, "turns.jsonl"),), None, tuple(padded))


def mode2(question: Question) -> Feed:
    padded: list[str] = []
    workspace = f"lme-{question.id}"
    files: dict[str, str] = {}
    ingests: list[tuple[str, str]] = []
    seeds: list[dict[str, object]] = []
    ordered = in_date_order(question.sessions)
    for place, session in enumerate(ordered, start=1):
        chat = f"{question.id}-s{place:02d}"
        name = f"{chat}.jsonl"
        files[name] = _jsonl(_turn_rows(_lines(session, padded)))
        ingests.append((chat, name))
        seeds.append({"id": chat, "workspace": workspace, "createdAt": parse_date_ms(session.date), "messages": []})
    question_chat = f"{question.id}-q"
    # the question chat is made when the question is asked: after the last session
    seeds.append({"id": question_chat, "workspace": workspace, "createdAt": parse_date_ms(ordered[-1].date) + 1000 if ordered else 0, "messages": []})
    files["seed.jsonl"] = _jsonl(seeds)
    return Feed(2, question_chat, files, tuple(ingests), "seed.jsonl", tuple(padded))


def build(question: Question, mode: int) -> Feed:
    if mode == 1:
        return mode1(question)
    if mode == 2:
        return mode2(question)
    raise FeedError(f"mode must be 1 or 2, got {mode}")
