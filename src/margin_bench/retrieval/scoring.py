"""Retrieval scores over a ranking of session ids, defined as in the official LongMemEval script (src/retrieval/eval_utils.py), so numbers compare.

A ranking is the id of every document in the question's corpus, best first, one entry per document (a session listed twice is two documents).
`gold` is the set of gold ids. For k:

    recall_any@k   1 if any gold id is among the first k documents, else 0
    recall_all@k   1 only if EVERY gold id is among the first k documents, else 0   (the official definition: all or nothing)
    ndcg_any@k     the official ndcg: relevance 1 for a document whose id is gold, ideal ordering over the whole corpus
    rr@k           1 / rank of the first gold document inside the first k, else 0   (ours, not in the paper)

recall and rr are exact fractions so a test can assert them; ndcg uses log2 and is a float.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction


def _top(ranked: Sequence[str], k: int) -> Sequence[str]:
    if k < 1:
        raise ValueError("k must be at least 1")
    return ranked[:k]


def recall_any(ranked: Sequence[str], gold: frozenset[str], k: int) -> Fraction:
    return Fraction(1 if any(r in gold for r in _top(ranked, k)) else 0)


def recall_all(ranked: Sequence[str], gold: frozenset[str], k: int) -> Fraction:
    if not gold:
        raise ValueError("a question needs at least one gold id")
    return Fraction(1 if gold <= set(_top(ranked, k)) else 0)


def reciprocal_rank(ranked: Sequence[str], gold: frozenset[str], k: int) -> Fraction:
    for position, item in enumerate(_top(ranked, k), start=1):
        if item in gold:
            return Fraction(1, position)
    return Fraction(0)


def _dcg(relevances: Sequence[int]) -> float:
    # the official form: the first item is not discounted, item i (1-based, i >= 2) is divided by log2(i)
    return float(sum(r if i == 0 else r / math.log2(i + 1) for i, r in enumerate(relevances)))


def ndcg_any(ranked: Sequence[str], gold: frozenset[str], k: int) -> float:
    """ranked must hold every document of the corpus (the ideal ordering is taken over all of them), as the official script does."""
    top = [1 if r in gold else 0 for r in _top(ranked, k)]
    ideal = sorted((1 if r in gold else 0 for r in ranked), reverse=True)[:k]
    best = _dcg(ideal)
    return 0.0 if best == 0 else _dcg(top) / best


def mean(values: Sequence[Fraction]) -> Fraction:
    if not values:
        raise ValueError("nothing to average")
    return sum(values, Fraction(0)) / len(values)
