"""The sign-code prefilter arm (C-445 S6 (e)): Margin's product ranks pieces by the Hamming distance of sign codes, keeps the closest `keep`, and scores only those exactly.
Hand-worked on four one-piece pages with 2-dimensional vectors; the query is (0.6, 0.8), sign code 0b11.

    page  vector         sign code  Hamming  cosine
    0     (1, 0)         0b01       1        0.600
    1     (0.8, 0.6)     0b11       0        0.960
    2     (-0.1, 0.995)  0b10       1        0.736
    3     (0.99, -0.14)  0b01       1        0.482
"""

from __future__ import annotations

from array import array
from pathlib import Path

import pytest

from margin_bench import margin
from margin_bench.retrieval.arms_dense import Embedder
from margin_bench.retrieval.cache import VectorCache
from margin_bench.retrieval.llama import Client
from margin_bench.retrieval.longmemeval import Question, Session, Turn
from margin_bench.retrieval.models import ModelSpec
from margin_bench.retrieval.turns import PageDenseArm
from margin_bench.retrieval.turns_prefilter import PagePrefilterDenseArm, hamming_rank, sign_bits, split_prefilter

SPEC = ModelSpec("fake", "fake.gguf", "embed", chunk_chars=900)
VECTORS = {"p0": (1.0, 0.0), "p1": (0.8, 0.6), "p2": (-0.1, 0.995), "p3": (0.99, -0.14)}
QUERY = (0.6, 0.8)


class FakeEmbedder(Embedder):
    def __init__(self, tmp: Path) -> None:
        super().__init__(Client("http://127.0.0.1:1"), SPEC, VectorCache(tmp / "v.sqlite"))

    def docs(self, texts: list[str]) -> list[array[float]]:
        return [array("f", VECTORS.get(t.split()[0], (0.0, 0.0))) for t in texts]

    def query(self, text: str) -> array[float]:
        return array("f", QUERY)


def question(texts: list[str]) -> Question:
    sessions = tuple(Session(f"s{i}", "d", (Turn("user", text, False),)) for i, text in enumerate(texts))
    return Question("q", "single-session-user", "anything", "2023/05/30", "x", False, frozenset(), sessions)


def test_sign_bits_set_bit_i_when_component_i_is_positive():
    assert sign_bits([1.0, 0.0, -1.0, 2.0]) == 0b1001
    assert sign_bits([0.0, 0.0]) == 0


def test_hamming_rank_keeps_the_closest_pieces_a_tie_to_the_earlier_piece_and_the_rest_unscored():
    groups = [[array("f", VECTORS[f"p{i}"])] for i in range(4)]
    # Hamming 1, 0, 1, 1: with keep 2 the kept pieces are page 1 (0) and page 0 (1, the earlier of the three tied)
    assert hamming_rank(array("f", QUERY), groups, keep=2) == [(1, 0), (0, 0)]


def test_exact_below_the_threshold_prefilter_above_it(tmp_path: Path):
    texts = ["p0", "p1", "p2", "p3"]
    exact = PagePrefilterDenseArm(FakeEmbedder(tmp_path), "user", keep=2, threshold=4)  # 4 pieces is not more than 4
    forced = PagePrefilterDenseArm(FakeEmbedder(tmp_path), "user", keep=2, threshold=3)  # 4 pieces is more than 3
    q = question(texts)
    exact.index(q)
    forced.index(q)

    assert exact.positions(q) == [1, 2, 0, 3]  # cosine .96, .736, .6, .482
    assert forced.positions(q) == [1, 0, 2, 3]  # page 2 was not kept: it sits after the kept pages, in page order, with page 3


def test_with_keep_at_least_the_piece_count_the_order_equals_exact(tmp_path: Path):
    q = question(["p0", "p1", "p2", "p3"])
    forced = PagePrefilterDenseArm(FakeEmbedder(tmp_path), "user", keep=1000, threshold=0)
    plain = PageDenseArm(FakeEmbedder(tmp_path), "user")
    forced.index(q)
    plain.index(q)

    assert forced.positions(q) == plain.positions(q) == [1, 2, 0, 3]


def test_a_page_scores_its_best_kept_piece(tmp_path: Path):
    long = "p3 " + "x" * 897 + " p1 yyy"  # two pieces: "p3 xxx..." (exactly 900 characters) and "p1 yyy" (the fake reads the first word)
    q = question(["p0", long, "p2"])
    arm = PagePrefilterDenseArm(FakeEmbedder(tmp_path), "user", keep=2, threshold=0)
    arm.index(q)

    # pieces: p0 (H1), page 1 piece a = p3 vector (H1), page 1 piece b = p1 vector (H0), p2 (H1): keep 2 = piece b, then piece p0 (earliest of the ties)
    assert arm.positions(q) == [1, 0, 2]


def test_an_arm_name_may_end_in_pf_and_a_keep_override():
    assert split_prefilter("p-dense-user") == ("p-dense-user", False, None)
    assert split_prefilter("p-dense-user-pf") == ("p-dense-user", True, None)
    assert split_prefilter("p-hyb8-both-pf250") == ("p-hyb8-both", True, 250)


@pytest.mark.needs_margin
def test_the_sign_code_and_the_defaults_are_marginss_own():
    margin.use_chatstore()
    import importlib

    vectors = importlib.import_module("chatstore.hybrid_vectors")
    vector = [0.3, -0.2, 0.0, 0.5, 0.1, -0.7, 0.9, 0.2, 0.4]
    assert int.from_bytes(vectors.sign_code(vector), "little") == sign_bits(vector)
    assert (vectors.Prefilter().threshold, vectors.Prefilter().keep) == (5000, 1000)
