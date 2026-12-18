"""The ranking arms. An arm indexes one question's sessions, then returns EVERY document of that corpus ranked for the question text, best first.

A document is one session, and a session listed twice in a haystack is two documents (as in the official script). A ranking is a list of session ids,
one per document. Documents an engine does not match are put after the matched ones in corpus order, so the list is always complete and always the same.

    Fts5Arm("user")    R0 as the official script sees it: the session is its user turns joined by a space; Margin's FTS5 file index ranks them
    Fts5Arm("both")    R0 as Margin stores a page: user turns in the "mine" column (counts 3x), assistant turns in the "other" column
    OfficialBm25Arm    the official `flat-bm25` retriever (rank_bm25's BM25Okapi on whitespace-split text, no stemming), reproduced in plain Python,
                       to check that this harness gives the numbers the paper's own pipeline gives

The FTS5 arms use `chatstore.fts_files.FileIndex`, the index Margin's notebook and episode search ship. It is read from a Margin checkout (`MARGIN_REPO`, see margin_bench/margin.py), never copied here. No model, no embeddings.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Literal, Protocol

from .. import margin
from .longmemeval import Question

TOP = 8  # what notebook_search and episode search return (notebook_rank.TOP)


class Arm(Protocol):
    name: str

    def index(self, question: Question) -> None: ...

    def rank(self, question: Question) -> list[str]: ...


def complete(matched: list[int], count: int) -> list[int]:
    """Document positions: the matched ones first, then every other position in corpus order."""
    seen = set(matched)
    return matched + [i for i in range(count) if i not in seen]


class Fts5Arm:
    def __init__(self, roles: Literal["user", "both"] = "user", folder: Path | None = None) -> None:
        self.roles = roles
        self.name = "R0 FTS5 (user turns, as the paper indexes)" if roles == "user" else "R0 FTS5 (user and assistant, as Margin stores a page)"
        self._own = tempfile.TemporaryDirectory(prefix="margin-bench-") if folder is None else None  # removed when the arm is dropped
        root = folder if folder is not None else Path(tempfile.gettempdir() if self._own is None else self._own.name)
        self._index = margin.file_index(root / f"r0-{roles}.sqlite")

    def index(self, question: Question) -> None:
        rows: dict[str, tuple[str, str]] = {}
        for position, session in enumerate(question.sessions):  # the key is the POSITION, so a repeated session id is two rows
            mine = " ".join(t.content for t in session.turns if t.role == "user")
            other = " ".join(t.content for t in session.turns if t.role != "user") if self.roles == "both" else ""
            rows[str(position)] = (mine, other)
        self._index.rebuild(question.id, rows, stamp="bench")

    def matches(self, question: Question) -> list[int]:
        """The positions FTS5 matched, best first (the ones it did not match are not ranked)."""
        return [int(str(h["key"])) for h in self._index.search(question.text, question.id, len(question.sessions))]

    def positions(self, question: Question) -> list[int]:
        return complete(self.matches(question), len(question.sessions))

    def rank(self, question: Question) -> list[str]:
        return [question.sessions[i].id for i in self.positions(question)]


class OfficialBm25Arm:
    """BM25Okapi as rank_bm25 defines it (k1 1.5, b 0.75, epsilon 0.25), over `text.split(" ")` tokens: case kept, no stop words, no stemming.

    Ties are broken by corpus order. The official script uses numpy's argsort, whose order among equal scores is not defined, so equal-score
    documents (mostly the ones that match nothing) can differ from the paper's run; `docs/evals` reports how much that moves the numbers."""

    name = "official flat-bm25 (reproduced)"
    K1, B, EPSILON = 1.5, 0.75, 0.25

    def __init__(self) -> None:
        self._docs: list[dict[str, int]] = []
        self._lengths: list[int] = []
        self._idf: dict[str, float] = {}
        self._avgdl = 0.0

    def index(self, question: Question) -> None:
        self._docs, self._lengths = [], []
        document_frequency: dict[str, int] = {}
        for session in question.sessions:
            tokens = " ".join(t.content for t in session.turns if t.role == "user").split(" ")
            counts: dict[str, int] = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            self._docs.append(counts)
            self._lengths.append(len(tokens))
            for token in counts:
                document_frequency[token] = document_frequency.get(token, 0) + 1
        size = len(self._docs)
        self._avgdl = sum(self._lengths) / size
        idf = {w: math.log(size - n + 0.5) - math.log(n + 0.5) for w, n in document_frequency.items()}
        floor = self.EPSILON * (sum(idf.values()) / len(idf))
        self._idf = {w: (v if v >= 0 else floor) for w, v in idf.items()}

    def _scores(self, question: Question) -> list[float]:
        scores = [0.0] * len(self._docs)
        for word in question.text.split(" "):  # a repeated query word counts again, as in the library
            weight = self._idf.get(word, 0.0)
            if weight == 0.0:
                continue
            for i, counts in enumerate(self._docs):
                f = counts.get(word, 0)
                scores[i] += weight * (f * (self.K1 + 1) / (f + self.K1 * (1 - self.B + self.B * self._lengths[i] / self._avgdl)))
        return scores

    def matches(self, question: Question) -> list[int]:
        """The positions that score above zero, best first (a document sharing no word with the question is not a match)."""
        scores = self._scores(question)
        return sorted((i for i, v in enumerate(scores) if v > 0.0), key=lambda i: (-scores[i], i))

    def positions(self, question: Question) -> list[int]:
        scores = self._scores(question)
        return sorted(range(len(scores)), key=lambda i: (-scores[i], i))

    def rank(self, question: Question) -> list[str]:
        return [question.sessions[i].id for i in self.positions(question)]
