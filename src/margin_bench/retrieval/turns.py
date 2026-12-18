"""Retrieval at Margin's own granularity: a PAGE, not a session (C-434 follow-up; brief 2 priority 3).

Margin's notebook stores one page per user turn: the person's words in one column, the assistant's reply (and anything else on the page) in the other
(`chatstore.notebook.Notebook._page_parts`). Search returns pages. The earlier comparison ranked whole sessions, as the paper does, so this module redoes it
with pages. A page here is one user turn plus the assistant turns that follow it, up to the next user turn; assistant turns that open a session
(8% of LongMemEval-S sessions start with one) form a page with an empty user part.

    gold page   a page of a gold session (`Question.paper_gold`) in which any turn carries `has_answer`
    page ids    "<session position>:<page number in the session>", unique even when a session id is listed twice
    collapse    a page ranking turned back into a session ranking (a session sits where its best page sits), scored against the paper's gold sessions,
                so the number can be set beside the earlier session-level run

Arms are the earlier ones moved to pages: FTS5 (`both` = user column and assistant column, `user` = user column only), dense (bge-small, the best cosine of the
page's passages), and hybrid (reciprocal rank fusion of the two, at a chosen depth).
"""

from __future__ import annotations

import math
import tempfile
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from .. import margin
from .arms import complete
from .arms_dense import FUSE_DEPTH, Embedder, cut, dot, rrf
from .longmemeval import Question, Session


@dataclass(frozen=True)
class Page:
    id: str
    session: int  # position of the session in the haystack
    user: str
    assistant: str
    has_answer: bool


def session_pages(session: Session, position: int) -> list[Page]:
    """The session's pages: a new page at every user turn; assistant turns join the page before them (or an empty-user page if they open the session)."""
    users: list[list[str]] = []
    others: list[list[str]] = []
    flags: list[bool] = []
    for turn in session.turns:
        if turn.role == "user" or not users:
            users.append([])
            others.append([])
            flags.append(False)
        (users if turn.role == "user" else others)[-1].append(turn.content)
        flags[-1] = flags[-1] or turn.has_answer
    return [Page(f"{position}:{n}", position, " ".join(u), " ".join(o), f) for n, (u, o, f) in enumerate(zip(users, others, flags))]


def pages_of(question: Question) -> list[Page]:
    return [page for position, session in enumerate(question.sessions) for page in session_pages(session, position)]


def assistant_scored(question: Question) -> bool:
    """A question the paper does NOT score because its evidence is only in the assistant's reply ("what did you recommend?"): not an abstention, no evidence flag on a user turn, one on an assistant turn."""
    return not question.abstention and not question.user_evidence() and any(t.has_answer for s in question.sessions for t in s.turns if t.role == "assistant")


def assistant_gold_sessions(question: Question) -> frozenset[str]:
    """The same rule as `Question.paper_gold`, with the evidence flag read on any turn."""
    return frozenset(s.id for s in question.sessions if "answer" in s.id and any(t.has_answer for t in s.turns))


def page_gold(question: Question, pages: list[Page], assistant_scope: bool = False) -> frozenset[str]:
    """Pages that hold the evidence: in a gold session, with the evidence flag on any of the page's turns."""
    gold_sessions = assistant_gold_sessions(question) if assistant_scope else question.paper_gold()
    return frozenset(p.id for p in pages if p.has_answer and question.sessions[p.session].id in gold_sessions)


def collapse(question: Question, pages: list[Page], order: list[int]) -> list[str]:
    """Session ids, best first: a session sits where its best-ranked page sits; sessions with no page come last, in corpus order."""
    seen: list[int] = []
    for index in order:
        position = pages[index].session
        if position not in seen:
            seen.append(position)
    return [question.sessions[i].id for i in complete(seen, len(question.sessions))]


class PageFts5Arm:
    """Margin's file index over pages: key = page id, "mine" = the user part, "other" = the assistant part (only when roles is "both")."""

    def __init__(self, roles: Literal["user", "both"] = "both", folder: Path | None = None) -> None:
        self.roles = roles
        self.name = f"pages FTS5 ({'user and assistant columns' if roles == 'both' else 'user column only'})"
        self._own = tempfile.TemporaryDirectory(prefix="margin-bench-") if folder is None else None
        root = folder if folder is not None else Path(self._own.name if self._own is not None else tempfile.gettempdir())
        self._index = margin.file_index(root / f"pages-{roles}.sqlite")
        self.pages: list[Page] = []

    def index(self, question: Question) -> None:
        self.pages = pages_of(question)
        rows = {str(i): (p.user, p.assistant if self.roles == "both" else "") for i, p in enumerate(self.pages)}
        self._index.rebuild(question.id, rows, stamp="bench")

    def matches(self, question: Question) -> list[int]:
        """Indexes (into `pages`) of the pages FTS5 matched, best first."""
        return [int(str(h["key"])) for h in self._index.search(question.text, question.id, max(len(self.pages), 1))]

    def positions(self, question: Question) -> list[int]:
        return complete(self.matches(question), len(self.pages))


class PageDenseArm:
    """The page's text is cut into passages of at most the model's chunk size; a page scores the best cosine of any passage with the question."""

    def __init__(self, embedder: Embedder, text: Literal["user", "both"] = "user") -> None:
        self.embedder, self.text = embedder, text
        self.name = f"pages dense ({embedder.spec.key}, {'user part' if text == 'user' else 'user and assistant'})"
        self.pages: list[Page] = []
        self._vectors: list[list[array[float]]] = []

    def index(self, question: Question) -> None:
        self.pages = pages_of(question)
        size = self.embedder.spec.chunk_chars
        pieces = [cut(p.user if self.text == "user" else f"{p.user} {p.assistant}", size) for p in self.pages]
        flat = self.embedder.docs([x for group in pieces for x in group])
        self._vectors, at = [], 0
        for group in pieces:
            self._vectors.append(flat[at : at + len(group)])
            at += len(group)

    def positions(self, question: Question) -> list[int]:
        query = self.embedder.query(question.text)
        scores = [max((dot(query, v) for v in group), default=-math.inf) for group in self._vectors]
        return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


class PageLexical(Protocol):
    name: str
    pages: list[Page]

    def index(self, question: Question) -> None: ...

    def matches(self, question: Question) -> list[int]: ...


class PageRanker(Protocol):
    name: str

    def index(self, question: Question) -> None: ...

    def positions(self, question: Question) -> list[int]: ...


class PageHybridArm:
    def __init__(self, fts: PageLexical, dense: PageRanker, depth: int = FUSE_DEPTH) -> None:
        self.fts, self.dense, self.depth = fts, dense, depth
        self.name = f"pages hybrid (RRF depth {depth}; {fts.name} + {dense.name})"

    @property
    def pages(self) -> list[Page]:
        return self.fts.pages

    def index(self, question: Question) -> None:
        self.fts.index(question)
        self.dense.index(question)

    def positions(self, question: Question) -> list[int]:
        fused = rrf([self.fts.matches(question), self.dense.positions(question)], depth=self.depth)
        return complete(fused, len(self.fts.pages))
