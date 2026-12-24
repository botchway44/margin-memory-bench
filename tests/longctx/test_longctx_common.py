"""The shared pieces of the long-context benchmarks, on invented numbers worked by hand. Offline; the FTS5 case needs a Margin checkout."""

from __future__ import annotations

from array import array
from typing import ClassVar

import pytest

from margin_bench.longctx.common import (
    PAIRED_HEAD,
    FastDenseArm,
    gold_rank,
    hit,
    paired,
    rank_arms,
    table_row,
)
from margin_bench.retrieval.arms import Fts5Arm
from margin_bench.retrieval.arms_dense import Embedder
from margin_bench.retrieval.longmemeval import Question, Session, Turn
from margin_bench.retrieval.models import ModelSpec


def question(text: str, docs: list[str]) -> Question:
    sessions = tuple(Session(str(i), "", (Turn("user", d, False),)) for i, d in enumerate(docs))
    return Question("q", "t", text, "", "", False, frozenset(), sessions)


class FakeEmbedder(Embedder):
    """Each text is a vector chosen by its first word; nothing is run."""

    def __init__(self) -> None:  # no server, no cache: the real __init__ is not called on purpose
        self.spec = ModelSpec("fake", "none", "embed", chunk_chars=1000)

    table: ClassVar[dict[str, tuple[float, float]]] = {"cat": (1.0, 0.0), "dog": (0.0, 1.0), "mix": (0.6, 0.8)}

    def _v(self, text: str) -> array[float]:
        x, y = self.table[text.split()[0]]
        return array("f", (x, y))

    def docs(self, texts: list[str]) -> list[array[float]]:
        return [self._v(t) for t in texts]

    def query(self, text: str) -> array[float]:
        return self._v(text)


class FakeFts(Fts5Arm):
    def __init__(self, matched: list[int]) -> None:  # no index: the real __init__ needs a Margin checkout
        self.matched = matched

    def matches(self, question: Question) -> list[int]:
        return self.matched


def test_gold_rank_is_one_based_and_zero_when_absent() -> None:
    assert gold_rank([4, 2, 7], [7]) == 3
    assert gold_rank([4, 2, 7], [9, 2]) == 2
    assert gold_rank([4, 2, 7], [9]) == 0
    assert gold_rank([], [1]) == 0


def test_hit_needs_a_rank_inside_k() -> None:
    assert hit(1, 1) and hit(3, 8) and not hit(0, 8) and not hit(9, 8)


def test_dense_top_orders_by_cosine_and_keeps_the_best_chunk_of_a_document() -> None:
    q = question("cat", ["dog a", "cat b", "mix c"])
    arm = FastDenseArm(FakeEmbedder(), depth=2)
    arm.index(q)
    assert arm.top("cat") == [1, 2]  # cat (1.0), then mix (0.6); dog (0.0) is cut by the depth


def test_dense_top_breaks_a_tie_by_position() -> None:
    q = question("cat", ["cat a", "cat b"])
    arm = FastDenseArm(FakeEmbedder())
    arm.index(q)
    assert arm.top("cat") == [0, 1]


def test_rank_arms_returns_only_what_each_arm_returns() -> None:
    q = question("cat", ["dog a", "cat b", "mix c", "dog d"])
    dense = FastDenseArm(FakeEmbedder())
    dense.index(q)
    ranked = rank_arms(FakeFts([3, 0]), dense, q)
    assert ranked["fts5"] == [3, 0]
    assert ranked["dense"] == [1, 2, 0, 3]  # 0 and 3 tie at cosine 0: position order
    # RRF (k=60): doc 0 = 1/62 + 1/63, doc 3 = 1/61 + 1/64, doc 1 = 1/61, doc 2 = 1/62
    assert ranked["hybrid"] == [3, 0, 1, 2]


def test_paired_with_equal_differences_has_a_point_interval() -> None:
    units = [("a", 0.0, 1.0), ("b", 0.0, 1.0), ("c", 1.0, 1.0)]
    p = paired(units, resamples=200)
    assert (p.n, p.wins, p.losses) == (3, 2, 0)
    assert p.a == pytest.approx(1 / 3) and p.b == 1.0 and p.diff == pytest.approx(2 / 3)
    assert p.low <= p.diff <= p.high


def test_paired_resamples_clusters_not_units() -> None:
    # one cluster holding two units that both win: every resample draws that cluster, so the interval is exactly the difference
    p = paired([("x", 0.0, 1.0), ("x", 0.0, 1.0)], resamples=50)
    assert p.low == p.high == 1.0


def test_paired_is_repeatable() -> None:
    units = [(str(i), float(i % 2), float(i % 3 == 0)) for i in range(30)]
    assert paired(units, resamples=300) == paired(units, resamples=300)


def test_table_row_counts_recall_at_k_and_wins() -> None:
    rows = [
        {"q": 0, "rank": {"fts5": 0, "dense": 1, "hybrid": 2}},
        {"q": 1, "rank": {"fts5": 1, "dense": 9, "hybrid": 1}},
        {"q": 2, "rank": {"fts5": 5, "dense": 0, "hybrid": 0}},
    ]
    line = table_row("k=3", rows, 3, lambda r: str(r["q"]))
    # fts5 hits: q1 only (1/3 = 33.3); dense: q0 (33.3); hybrid: q0, q1 (66.7); hybrid wins q0, loses nothing
    assert line.startswith("| k=3 | 3 | 33.3 | 33.3 | 66.7 | +33.3 [") and line.endswith("| 1 / 0 |")
    assert PAIRED_HEAD.splitlines()[0].count("|") == line.count("|")


@pytest.mark.needs_margin
def test_the_fts5_arm_fetches_only_its_depth(tmp_path: object) -> None:
    from margin_bench.longctx.common import DepthFts5Arm

    q = question("apple pie", [f"apple pie number {i}" for i in range(10)])
    arm = DepthFts5Arm(depth=3)
    arm.index(q)
    assert len(arm.matches(q)) == 3
