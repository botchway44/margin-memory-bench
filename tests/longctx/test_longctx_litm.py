"""Lost in the Middle loading, pooling and tables, on a tiny invented file. Offline except the one test that runs Margin's FTS5."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from margin_bench.longctx import litm
from margin_bench.longctx.common import ARMS, rank_of
from margin_bench.retrieval.arms_dense import Embedder
from margin_bench.retrieval.models import ModelSpec


def write(path: Path, questions: list[dict[str, object]]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as out:
        for q in questions:
            out.write(json.dumps(q) + "\n")


def record(question: str, gold_at: int, tag: str, *, also_gold: int | None = None, gold_text: str | None = None) -> dict[str, object]:
    ctxs = [{"id": str(i), "title": f"T{tag}{i}", "text": gold_text if gold_text is not None and i == gold_at else f"text {tag} {i}", "score": "1", "hasanswer": i == gold_at, "original_retrieval_index": i,
             "isgold": i == gold_at or i == also_gold} for i in range(20)]
    return {"question": question, "answers": ["a"], "ctxs": ctxs}


def test_load_checks_the_gold_position(tmp_path: Path) -> None:
    write(tmp_path / "f.gz", [record("who?", 9, "a"), record("what?", 9, "b")])
    items = litm.load(tmp_path / "f.gz", 9)
    assert [i.index for i in items] == [0, 1] and items[0].gold == 9 and len(items[0].passages) == 20
    with pytest.raises(ValueError, match="gold at 4"):
        litm.load(tmp_path / "f.gz", 4)


def test_load_limit_and_two_golds_are_handled(tmp_path: Path) -> None:
    bad = record("who?", 3, "a", also_gold=5)
    write(tmp_path / "f.gz", [record("ok?", 3, "a"), bad])
    assert len(litm.load(tmp_path / "f.gz", 3, limit=1)) == 1
    with pytest.raises(ValueError):
        litm.load(tmp_path / "f.gz", 3)


def test_pool_keeps_one_copy_of_a_shared_passage(tmp_path: Path) -> None:
    a, b = record("q1", 0, "a"), record("q2", 0, "a")  # the same 20 passages under two questions
    write(tmp_path / "f.gz", [a, b])
    texts, at = litm.pool_of(litm.load(tmp_path / "f.gz", 0))
    assert len(texts) == 20 and len(at) == 20


def test_score_row_stores_the_gold_rank_per_arm() -> None:
    row = litm.score_row("pooled", 4, 7, {"fts5": [3, 4], "dense": [9], "hybrid": [4, 3]}, 4)
    assert row == {"mode": "pooled", "pos": 4, "q": 7, "rank": {"fts5": 2, "dense": 0, "hybrid": 1}}


def test_tables_report_each_position_and_the_spread() -> None:
    rows = [{"mode": mode, "pos": pos, "q": q, "rank": {arm: r for arm, r in zip(ARMS, (0, 2, 1))}} for mode in ("pooled", "per-question") for pos in (0, 9) for q in range(4)]
    text = litm.tables(rows)
    assert text.startswith("## Primary comparison") and "gold at 0" in text and "gold at 9" in text
    assert "Spread between the best and the worst gold position (points): fts5 0.00, dense 0.00, hybrid 0.00" in text


@pytest.mark.needs_margin
def test_pooled_finds_a_gold_passage_by_its_words(tmp_path: Path) -> None:
    from array import array

    class FakeEmbedder(Embedder):
        def __init__(self) -> None:  # no server, no cache
            self.spec = ModelSpec("fake", "none", "embed", chunk_chars=900)

        def _v(self, text: str) -> array[float]:
            return array("f", (1.0, 0.0) if "zebra" in text else (0.0, 1.0))

        def docs(self, texts: list[str]) -> list[array[float]]:
            return [self._v(t) for t in texts]

        def query(self, text: str) -> array[float]:
            return self._v(text)

    qs = []
    for n in range(3):
        qs.append(record(f"zebra question {n}", 0, f"x{n}", gold_text=f"the zebra number {n} lives here"))
    write(tmp_path / "f.gz", qs)
    items = litm.load(tmp_path / "f.gz", 0)
    rows = litm.pooled({0: items}, FakeEmbedder(), progress=False)
    assert len(rows) == 3 and all(r["mode"] == "pooled" for r in rows)
    fts_ranks = [rank_of(r, "fts5") for r in rows]
    assert all(rank >= 1 for rank in fts_ranks)  # the word "zebra" and the number find the gold passage
