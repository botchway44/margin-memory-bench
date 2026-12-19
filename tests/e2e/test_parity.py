"""PARITY (C-445 S6): the benchmark's proxy ranks like Margin's own hybrid search. Needs a Margin checkout (`MARGIN_REPO`, read only); skipped without one.

Two real stores on random loopback ports hold the same 30 invented chats. Store A is the product (`MARGIN_SEARCH=hybrid`, `--embedding-url` = the benchmark's fake embedding server).
Store B is words only behind the benchmark's proxy (`Hybrid`: re-ranker, same fake embeddings). The 30 questions of `parity_data` go through the message search and the notebook search of both;
the replies must be equal (order, scores, fields). `parity_compare.ALLOWED` lists the narrow differences excused, if any.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from .parity_compare import TOP_K, differences, items_of, top
from .parity_data import Query, make_queries
from .parity_rig import Rig, rig

pytestmark = pytest.mark.needs_margin


@pytest.fixture(scope="module")
def stores(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    with rig(tmp_path_factory.mktemp("parity")) as built:
        yield built


QUERIES = make_queries()


def test_both_sides_hold_the_same_haystack(stores: Rig) -> None:
    messages = sum(len(c.turns) for c in stores.chats)
    pages = sum(len(c.turns) // 2 for c in stores.chats)
    assert (stores.status.embedded_messages, stores.status.embedded_pages) == (messages, pages)  # the tool and synthetic rows are left out by the word index and so by the vectors
    assert stores.proxy_chats_indexed == len(stores.chats)


@pytest.mark.parametrize("query", QUERIES, ids=[q.label() for q in QUERIES])
def test_the_product_and_the_proxy_rank_alike(stores: Rig, query: Query) -> None:
    product, proxy = stores.product(query), stores.proxy(query)
    assert items_of(product, query.route) or query.kind == "nohit" or query.route == "notebook"  # a question with an empty answer would prove nothing
    assert top(product, query.route, TOP_K) == top(proxy, query.route, TOP_K)
    assert differences(query.route, product, proxy) == []


def test_the_questions_reach_every_tie_and_depth_case(stores: Rig) -> None:
    """The set is only worth something if it contains replies where the order is decided by the tie rule and by the depth of 50."""
    replies = {q.label(): stores.product(q) for q in QUERIES}
    longest = max(len(items_of(r, "messages")) for q, r in zip(QUERIES, replies.values(), strict=True) if q.route == "messages")
    assert longest == 50  # a question with no word hit and limit 100: exactly the first 50 of the meaning list
    tied = 0
    for q, reply in zip(QUERIES, replies.values(), strict=True):
        scores = [i["score"] for i in items_of(reply, q.route)]
        tied += q.kind == "tie" and len(scores) != len(set(scores))
    assert tied >= 2  # equal fused scores inside a reply of the tie questions: the tie order decides them
