"""The arms that use a model: dense (R1), hybrid (R2), hybrid then rerank (R3), FTS5 then rerank (R4). docs/plans/memory-search-compare.md section 3c.

Every arm works on document POSITIONS (a session listed twice is two documents) and returns the session ids in ranked order, complete, like `arms.py`.

    R1 dense   each user turn is cut into passages of at most `chunk_chars`; a session scores the best cosine of any of its passages with the question
    R2 hybrid  reciprocal rank fusion (k = 60, equal weights) of the FTS5 matches and the dense ranking, each cut to its first 50
    R3         R2's first 30, rescored by a cross-encoder reranker; the rest keep R2's order
    R4         R0's first 30 matches, rescored by the same reranker; the rest keep R0's order
"""

from __future__ import annotations

import math
from array import array
from typing import Protocol

from .arms import complete
from .cache import VectorCache, key_of
from .llama import Client, LlamaError
from .longmemeval import Question, Session
from .models import ModelSpec

RRF_K = 60
FUSE_DEPTH = 50
RERANK_DEPTH = 30
BATCH = 16


def cut(text: str, chunk_chars: int) -> list[str]:
    """The text cut at spaces into pieces of at most chunk_chars characters (a single longer word is cut); empty text gives no piece."""
    out: list[str] = []
    piece: list[str] = []
    length = 0
    for word in text.split():
        word = word[:chunk_chars]
        if piece and length + 1 + len(word) > chunk_chars:
            out.append(" ".join(piece))
            piece, length = [], 0
        length += len(word) + (1 if piece else 0)
        piece.append(word)
    if piece:
        out.append(" ".join(piece))
    return out


def passages(session: Session, chunk_chars: int) -> list[str]:
    """The session's user turns, each cut at spaces into pieces of at most chunk_chars characters (a single longer word is cut); empty turns are dropped."""
    return [piece for turn in session.turns if turn.role == "user" for piece in cut(turn.content, chunk_chars)]


def normalise(vector: list[float]) -> array[float]:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return array("f", (x / norm for x in vector))


def dot(a: array[float], b: array[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class Embedder:
    def __init__(self, client: Client, spec: ModelSpec, cache: VectorCache) -> None:
        self.client, self.spec, self.cache = client, spec, cache
        self.shortened = 0  # texts the server refused as too long, retried shorter (reported, never silent)

    def _vectors(self, texts: list[str]) -> list[array[float]]:
        keys = [key_of(self.spec.key, t) for t in texts]
        have = self.cache.get(list(dict.fromkeys(keys)))
        missing = [i for i, k in enumerate(keys) if k not in have]
        for start in range(0, len(missing), BATCH):
            batch = list(dict.fromkeys(missing[start : start + BATCH]))
            fresh = self._embed([texts[i] for i in batch])
            stored = {keys[i]: normalise(v) for i, v in zip(batch, fresh)}
            self.cache.put(stored)
            have.update(stored)
        return [have[k] for k in keys]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """The whole batch; if the server refuses it (a passage over the model's context), each text alone, a refused text cut in half until it fits."""
        try:
            return self.client.embed(texts)
        except LlamaError:
            out: list[list[float]] = []
            for text in texts:
                piece = text
                while True:
                    try:
                        out.append(self.client.embed([piece])[0])
                        break
                    except LlamaError:
                        if len(piece) < 20:
                            raise
                        piece = piece[: len(piece) // 2]
                        self.shortened += 1
            return out

    def docs(self, texts: list[str]) -> list[array[float]]:
        return self._vectors([self.spec.doc_prefix + t for t in texts])

    def query(self, text: str) -> array[float]:
        return self._vectors([self.spec.query_prefix + text])[0]


class DenseArm:
    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self.name = f"R1 dense ({embedder.spec.key})"
        self._vectors: list[list[array[float]]] = []

    def index(self, question: Question) -> None:
        pieces = [passages(s, self.embedder.spec.chunk_chars) for s in question.sessions]
        flat = self.embedder.docs([p for group in pieces for p in group])
        self._vectors, at = [], 0
        for group in pieces:
            self._vectors.append(flat[at : at + len(group)])
            at += len(group)

    def positions(self, question: Question) -> list[int]:
        query = self.embedder.query(question.text)
        scores = [max((dot(query, v) for v in group), default=-math.inf) for group in self._vectors]
        return sorted(range(len(scores)), key=lambda i: (-scores[i], i))

    def rank(self, question: Question) -> list[str]:
        return [question.sessions[i].id for i in self.positions(question)]


def rrf_scores(rankings: list[list[int]], k: int = RRF_K, depth: int = FUSE_DEPTH) -> dict[int, float]:
    """Reciprocal rank fusion: a document scores the sum of 1/(k + rank) over the lists that hold it in their first `depth` (rank starts at 1)."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, position in enumerate(ranking[:depth], start=1):
            score[position] = score.get(position, 0.0) + 1.0 / (k + rank)
    return score


def rrf(rankings: list[list[int]], k: int = RRF_K, depth: int = FUSE_DEPTH) -> list[int]:
    """The fused order: best score first, a tie to the smaller position."""
    score = rrf_scores(rankings, k, depth)
    return sorted(score, key=lambda i: (-score[i], i))


class Staged(Protocol):
    name: str

    def index(self, question: Question) -> None: ...

    def positions(self, question: Question) -> list[int]: ...


class Lexical(Protocol):
    """A word-matching arm that can name the positions it matched, best first (FTS5, or the plain BM25 of the paper)."""

    name: str

    def index(self, question: Question) -> None: ...

    def matches(self, question: Question) -> list[int]: ...


class HybridArm:
    def __init__(self, fts: Lexical, dense: DenseArm, label: str = "FTS5") -> None:
        self.fts, self.dense = fts, dense
        self.name = f"R2 hybrid ({label} + dense {dense.embedder.spec.key}, RRF)"

    def index(self, question: Question) -> None:
        self.fts.index(question)
        self.dense.index(question)

    def positions(self, question: Question) -> list[int]:
        fused = rrf([self.fts.matches(question), self.dense.positions(question)])
        return complete(fused, len(question.sessions))

    def rank(self, question: Question) -> list[str]:
        return [question.sessions[i].id for i in self.positions(question)]


class RerankArm:
    def __init__(self, first: Staged, client: Client, spec: ModelSpec, label: str) -> None:
        self.first, self.client, self.spec = first, client, spec
        self.name = f"{label} ({spec.key})"

    def index(self, question: Question) -> None:
        self.first.index(question)

    def positions(self, question: Question) -> list[int]:
        order = self.first.positions(question)
        head, rest = order[:RERANK_DEPTH], order[RERANK_DEPTH:]
        texts = [" ".join(t.content for t in question.sessions[i].turns if t.role == "user")[: self.spec.doc_chars] or " " for i in head]
        scores = self.client.rerank(question.text, texts)
        reordered = sorted(range(len(head)), key=lambda j: (-scores[j], j))  # a tie keeps the first stage's order
        return [head[j] for j in reordered] + rest

    def rank(self, question: Question) -> list[str]:
        return [question.sessions[i].id for i in self.positions(question)]
