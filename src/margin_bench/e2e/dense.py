"""The dense side of the hybrid arm: a store's page and message texts embedded once per conversation, and cosine ranking against a query.

`CachedDense` wraps margin_bench.retrieval's `Embedder` (bge-small through a CPU llama-server, vectors kept on disk by model and exact text, `margin_bench/retrieval/cache.py`). `DenseIndex` holds the
vectors in memory. `index(conv)` embeds a conversation's texts ONCE: a second call for the same conversation does nothing. A text that shows up later (the question's
own chat grows while it is asked) is embedded when a query first needs it (`late`).
"""

from __future__ import annotations

import hashlib
import threading
from array import array
from typing import Protocol

from margin_bench.retrieval.arms_dense import Embedder, dot

from .storeread import StoreReader


class Dense(Protocol):
    chunk_chars: int
    key: str

    def docs(self, texts: list[str]) -> list[array[float]]: ...

    def query(self, text: str) -> array[float]: ...


class CachedDense:
    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self.chunk_chars = embedder.spec.chunk_chars
        self.key = embedder.spec.key

    def docs(self, texts: list[str]) -> list[array[float]]:
        return self.embedder.docs(texts)

    def query(self, text: str) -> array[float]:
        return self.embedder.query(text)


def pieces(text: str, size: int) -> list[str]:
    """The text cut at spaces into pieces of at most `size` characters (a longer single word is cut); never empty for a text with words."""
    out: list[str] = []
    piece: list[str] = []
    length = 0
    for word in text.split():
        word = word[:size]
        if piece and length + 1 + len(word) > size:
            out.append(" ".join(piece))
            piece, length = [], 0
        length += len(word) + (1 if piece else 0)
        piece.append(word)
    if piece:
        out.append(" ".join(piece))
    return out


def _stamp(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def page_doc(conv: str, page: int, text: str) -> str:
    """A document name that changes with the text, so a page that grew (the chat's latest page) is embedded again."""
    return f"page|{conv}|{page}|{_stamp(text)}"


def message_doc(message_id: str, text: str) -> str:
    return f"message|{message_id}|{_stamp(text)}"


class DenseIndex:
    def __init__(self, dense: Dense, reader: StoreReader) -> None:
        self.dense, self.reader = dense, reader
        self._vectors: dict[str, list[array[float]]] = {}
        self._done: set[str] = set()
        self._lock = threading.RLock()  # the proxy answers on several threads; the vectors, the cache file and the model server are used one at a time
        self.indexed: list[str] = []  # the conversations `index` embedded, in order (a test reads it)
        self.late = 0  # documents embedded at query time because they were not there at `index`

    def _add(self, texts: dict[str, str]) -> None:
        cut = {doc: pieces(text, self.dense.chunk_chars) for doc, text in texts.items()}
        flat = [p for group in cut.values() for p in group]
        vectors = self.dense.docs(flat) if flat else []
        at = 0
        for doc, group in cut.items():
            self._vectors[doc] = vectors[at : at + len(group)]
            at += len(group)

    def index(self, conv: str) -> bool:
        """Embed the notebook pages and the messages of one chat. True when it did; False when this chat was indexed already."""
        with self._lock:
            if conv in self._done:
                return False
            self._done.add(conv)
            self.indexed.append(conv)
            texts = {page_doc(conv, n, text): text for n, text in self.reader.pages(conv).items()}
            texts.update({message_doc(m.id, m.text): m.text for m in self.reader.messages([conv])})
            self._add(texts)
            return True

    def ensure(self, texts: dict[str, str]) -> None:
        """Embed what `index` had not seen (the documents of a query that are not in memory)."""
        with self._lock:
            missing = {d: t for d, t in texts.items() if d not in self._vectors}
            if missing:
                self.late += len(missing)
                self._add(missing)

    def ranking(self, query: str, texts: dict[str, str]) -> list[str]:
        """Every document of `texts` by its best piece's cosine with the query, best first (a tie keeps the order of `texts`)."""
        with self._lock:
            self.ensure(texts)
            asked = self.dense.query(query)
            score = {doc: max((dot(asked, v) for v in self._vectors[doc]), default=float("-inf")) for doc in texts}
        order = {doc: i for i, doc in enumerate(texts)}
        return sorted(texts, key=lambda d: (-score[d], order[d]))
