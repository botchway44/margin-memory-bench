"""Read LongMemEval (cleaned) into plain objects, strictly: a file that is not shaped as expected is an error, never a silent skip.

One question = one question text, the chat sessions it is asked over (the "haystack"), and the ids of the sessions that hold the answer (the gold).
For retrieval the unit is a SESSION. The methods `paper_scored` and `paper_gold` follow the official evaluation script (src/retrieval/run_retrieval.py in the
LongMemEval repository) so our numbers can be compared with published ones. `abstention` questions (id ends `_abs`) have an evidence session too, but the right answer is "not mentioned",
so the report keeps them apart (docs/plans/memory-search-compare.md section 9).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


class DatasetError(ValueError):
    """The file is not LongMemEval-shaped; the message names the question and the field."""


@dataclass(frozen=True)
class Turn:
    role: str
    content: str
    has_answer: bool


@dataclass(frozen=True)
class Session:
    id: str
    date: str
    turns: tuple[Turn, ...]

    def text(self) -> str:
        """The session as one document: `role: content` per turn."""
        return "\n".join(f"{t.role}: {t.content}" for t in self.turns)


@dataclass(frozen=True)
class Question:
    id: str
    type: str
    text: str
    date: str
    answer: str
    abstention: bool
    gold: frozenset[str]  # ids of the sessions that hold the answer
    sessions: tuple[Session, ...]
    feed_id: str | None = None  # questions with the same feed_id share ONE fed history (the sessions are identical); each is still asked on its own copy of it

    @property
    def feed_key(self) -> str:
        """What names the fed store: the shared feed id when there is one, else the question id."""
        return self.feed_id or self.id

    def user_evidence(self) -> bool:
        """Does any USER turn carry the evidence flag? The official script scores only such questions (see `paper_gold`)."""
        return any(t.has_answer for s in self.sessions for t in s.turns if t.role == "user")

    def paper_gold(self) -> frozenset[str]:
        """The gold ids the official script uses: a session whose id contains 'answer' and whose user turns hold the evidence."""
        return frozenset(
            s.id for s in self.sessions if "answer" in s.id and any(t.has_answer for t in s.turns if t.role == "user")
        )

    def paper_scored(self) -> bool:
        """The official script skips abstention questions and questions with no evidence on a user turn."""
        return not self.abstention and self.user_evidence()


def _str(item: dict[str, object], key: str, where: str) -> str:
    value = item.get(key)
    if not isinstance(value, str):
        raise DatasetError(f"{where}: '{key}' must be text")
    return value


def _list(item: dict[str, object], key: str, where: str) -> list[object]:
    value = item.get(key)
    if not isinstance(value, list):
        raise DatasetError(f"{where}: '{key}' must be a list")
    return value


def _strs(values: list[object], what: str, where: str) -> list[str]:
    out: list[str] = []
    for value in values:
        if not isinstance(value, str):
            raise DatasetError(f"{where}: every entry of '{what}' must be text")
        out.append(value)
    return out


def _turn(raw: object, where: str) -> Turn:
    if not isinstance(raw, dict):
        raise DatasetError(f"{where}: a turn must be an object")
    role = raw.get("role")
    content = raw.get("content")
    if not isinstance(role, str) or not isinstance(content, str):
        raise DatasetError(f"{where}: a turn needs text 'role' and 'content'")
    flag = raw.get("has_answer", False)
    if not isinstance(flag, bool):
        raise DatasetError(f"{where}: 'has_answer' must be true or false")
    return Turn(role, content, flag)


def _question(raw: object, index: int) -> Question:
    if not isinstance(raw, dict):
        raise DatasetError(f"item {index}: must be an object")
    qid = _str(raw, "question_id", f"item {index}")
    where = f"question {qid}"
    ids = _strs(_list(raw, "haystack_session_ids", where), "haystack_session_ids", where)
    dates = _strs(_list(raw, "haystack_dates", where), "haystack_dates", where)
    chats = _list(raw, "haystack_sessions", where)
    if not (len(ids) == len(dates) == len(chats)):
        raise DatasetError(f"{where}: haystack_session_ids, haystack_dates and haystack_sessions must be the same length")
    sessions: list[Session] = []
    for sid, date, chat in zip(ids, dates, chats):
        if not isinstance(chat, list):
            raise DatasetError(f"{where}: session {sid} must be a list of turns")
        # A session id can appear twice in one haystack (13 of 500 questions in the cleaned S file: exact copies, never gold). The official
        # evaluation keeps both copies as separate documents, so we do too; a copy takes a rank slot like any document.
        sessions.append(Session(sid, date, tuple(_turn(t, f"{where}, session {sid}") for t in chat)))
    gold = frozenset(_strs(_list(raw, "answer_session_ids", where), "answer_session_ids", where))
    if not gold:
        raise DatasetError(f"{where}: no answer_session_ids")
    missing = gold - set(ids)
    if missing:
        raise DatasetError(f"{where}: answer session(s) not in the haystack: {sorted(missing)}")
    answer = raw.get("answer")
    feed_id = raw.get("feed_id")
    if feed_id is not None and (not isinstance(feed_id, str) or not feed_id):
        raise DatasetError(f"{where}: 'feed_id' must be non-empty text when present")
    return Question(
        id=qid,
        type=_str(raw, "question_type", where),
        text=_str(raw, "question", where),
        date=_str(raw, "question_date", where),
        answer=answer if isinstance(answer, str) else str(answer),
        abstention=qid.endswith("_abs"),
        gold=gold,
        sessions=tuple(sessions),
        feed_id=feed_id,
    )


def _fed(question: Question) -> tuple[tuple[str, tuple[tuple[str, str], ...]], ...]:
    """What is fed of a question's haystack: each session's date and its turns' role and text (ids and the evidence flags differ between the questions of a shared feed and are never fed)."""
    return tuple((s.date, tuple((t.role, t.content) for t in s.turns)) for s in question.sessions)


def parse(text: str) -> list[Question]:
    data: object = json.loads(text)
    if not isinstance(data, list):
        raise DatasetError("the file must hold a list of questions")
    questions = [_question(item, i) for i, item in enumerate(data)]
    if len({q.id for q in questions}) != len(questions):
        raise DatasetError("a question_id appears twice")
    first: dict[str, Question] = {}
    for q in questions:
        if q.feed_id is not None:
            other = first.setdefault(q.feed_id, q)
            if _fed(other) != _fed(q):
                raise DatasetError(f"questions {other.id} and {q.id} share feed_id {q.feed_id!r} but their sessions differ: one feed is fed once and asked for both")
    return questions


def load(path: Path) -> list[Question]:
    return parse(path.read_text(encoding="utf-8"))


def stream(path: Path, chunk: int = 8 << 20) -> Iterator[Question]:
    """The questions of a file one at a time, so the 2.7 GB M split never sits in memory: a JSON array is read object by object.

    Same checks as `parse`. The memory used is about one question plus one chunk.
    """
    decoder = json.JSONDecoder()
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        buffer = ""
        eof = False
        position = 0
        index = 0
        started = False
        while True:
            # skip whitespace and the commas between objects
            while position < len(buffer) and buffer[position] in " \t\r\n,":
                position += 1
            if position >= len(buffer):
                if eof:
                    raise DatasetError("the file ended before the closing ]")
                buffer, position = handle.read(chunk), 0
                eof = buffer == ""
                continue
            if not started:
                if buffer[position] != "[":
                    raise DatasetError("the file must hold a list of questions")
                started, position = True, position + 1
                continue
            if buffer[position] == "]":
                return
            try:
                item, end = decoder.raw_decode(buffer, position)
            except json.JSONDecodeError:
                if eof:
                    raise
                more = handle.read(chunk)
                eof = more == ""
                buffer = buffer[position:] + more
                position = 0
                continue
            question = _question(item, index)
            if question.id in seen:
                raise DatasetError("a question_id appears twice")
            seen.add(question.id)
            yield question
            index += 1
            position = end
            if position > chunk:  # drop what was already read, so the buffer stays about one chunk
                buffer, position = buffer[position:], 0
