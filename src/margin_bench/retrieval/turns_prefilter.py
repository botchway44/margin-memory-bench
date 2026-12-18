"""The product's sign-code prefilter on the page dense arm (C-445 S6 (e); plan hybrid-search.md section 2.1).

Margin's `chatstore.hybrid_vectors.VectorIndex.search`, when more than `Prefilter.threshold` pieces are in scope, takes the sign code of the (normalised) query (bit i set when
component i > 0), ranks every piece by the Hamming distance of its sign code to it (a tie to the piece stored first), keeps the closest `Prefilter.keep` pieces, and scores only
those with the exact cosine; a document scores its best kept piece, and a document with no kept piece is not in the dense list at all. This arm does the same over a question's pages,
with `keep` and `threshold` given by the caller (the runner reads Margin's own defaults, 1000 and 5000; `threshold=0` forces the prefilter on). A page with no kept piece sits after
the scored pages, in page order (the benchmark's rankings are complete lists; in the product such a page is simply absent from the dense list).
"""

from __future__ import annotations

import importlib
import math
import re
from array import array
from collections.abc import Sequence
from typing import Literal

from .. import margin
from .arms_dense import Embedder, dot
from .longmemeval import Question
from .turns import PageDenseArm


def sign_bits(vector: Sequence[float]) -> int:
    """Bit i is set when component i is greater than 0 (the integer behind Margin's `sign_code` bytes, little-endian)."""
    bits = 0
    for i, x in enumerate(vector):
        if x > 0:
            bits |= 1 << i
    return bits


def hamming_rank(query: array[float], groups: list[list[array[float]]], keep: int) -> list[tuple[int, int]]:
    """(page, piece) of the `keep` pieces whose sign code is nearest the query's, nearest first; a tie goes to the piece that comes first in page order."""
    asked = sign_bits(query)
    coded = [((asked ^ sign_bits(v)).bit_count(), flat, page, piece) for flat, (page, piece, v) in enumerate((p, i, v) for p, group in enumerate(groups) for i, v in enumerate(group))]
    coded.sort(key=lambda c: (c[0], c[1]))
    return [(page, piece) for _, _, page, piece in coded[:keep]]


def split_prefilter(name: str) -> tuple[str, bool, int | None]:
    """An arm name without its prefilter ending: ("p-dense-user-pf250") is ("p-dense-user", True, 250); "-pf" alone uses Margin's own keep (None)."""
    found = re.search(r"-pf(\d*)$", name)
    if found is None:
        return name, False, None
    return name[: found.start()], True, int(found.group(1)) if found.group(1) else None


def margin_prefilter() -> tuple[int, int]:
    """(keep, threshold) as Margin's own `Prefilter` defines them (needs MARGIN_REPO): read, never copied here."""
    margin.use_chatstore()
    vectors = importlib.import_module("chatstore.hybrid_vectors")
    prefilter = vectors.Prefilter()
    return int(prefilter.keep), int(prefilter.threshold)


class PagePrefilterDenseArm(PageDenseArm):
    def __init__(self, embedder: Embedder, text: Literal["user", "both"] = "user", keep: int = 1000, threshold: int = 5000) -> None:
        super().__init__(embedder, text)
        self.keep, self.threshold = keep, threshold
        self.name += f", sign-code prefilter keep {keep} above {threshold} pieces"
        self.prefiltered = 0  # questions where the prefilter was used (more than `threshold` pieces)

    def positions(self, question: Question) -> list[int]:
        pieces = sum(len(group) for group in self._vectors)
        if pieces <= self.threshold:
            return super().positions(question)
        self.prefiltered += 1
        query = self.embedder.query(question.text)
        scores = [-math.inf] * len(self._vectors)
        for page, piece in hamming_rank(query, self._vectors, self.keep):
            scores[page] = max(scores[page], dot(query, self._vectors[page][piece]))
        return sorted(range(len(scores)), key=lambda i: (-scores[i], i))
