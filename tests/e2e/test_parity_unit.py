"""Parity, the part that always runs (no Margin checkout): the fusion constants and tie rule of the proxy worked by hand, the comparator, and the shape of the invented haystack."""

from __future__ import annotations

from margin_bench.e2e.rerank import fuse

from .parity_compare import ALLOWED, differences, top
from .parity_data import CHATS, make_chats, make_queries

RRF_K = 60  # written out on purpose: importing the proxy's own constant would let a changed constant pass its own test
DEPTH = 50


def test_fuse_scores_by_hand() -> None:
    got = dict(fuse(["a", "b"], ["b", "c"], ["a", "b", "c"]))
    assert got == {"b": 1 / (RRF_K + 2) + 1 / (RRF_K + 1), "a": 1 / (RRF_K + 1), "c": 1 / (RRF_K + 2)}
    assert [k for k, _ in fuse(["a", "b"], ["b", "c"], ["a", "b", "c"])] == ["b", "a", "c"]


def test_a_tie_goes_to_the_first_key_of_the_tie_order() -> None:
    assert [k for k, _ in fuse(["x"], ["y"], ["x", "y"])] == ["x", "y"]
    assert [k for k, _ in fuse(["x"], ["y"], ["y", "x"])] == ["y", "x"]


def test_only_the_first_50_of_the_meaning_list_count_and_word_hits_past_50_continue() -> None:
    keys = [f"k{n:03d}" for n in range(60)]
    got = fuse([], keys, keys)
    assert len(got) == DEPTH and got[-1] == ("k049", 1 / (RRF_K + DEPTH))
    words = fuse(keys, [], keys)
    assert len(words) == 60 and words[55] == ("k055", 1 / (RRF_K + 56))


def reply(*items: dict[str, object], more: bool = False) -> dict[str, object]:
    return {"items": list(items), "hasMore": more}


def test_the_comparator_sees_order_score_and_field_differences() -> None:
    one: dict[str, object] = {"id": "1", "kind": "message", "score": 0.5}
    two: dict[str, object] = {"id": "2", "kind": "message", "score": 0.4}
    a = reply(one, two)
    assert differences("messages", a, reply(dict(one), dict(two))) == []
    assert "order" in differences("messages", a, reply(two, one))[0]
    assert "score" in differences("messages", a, reply({**one, "score": 0.51}, two))[0]
    assert "hasMore" in differences("messages", a, reply(one, two, more=True))[0]
    assert top(a, "messages", 1) == ["message|1"]


def test_no_difference_is_excused() -> None:
    assert ALLOWED == {}


def test_the_haystack_and_the_questions() -> None:
    chats = make_chats()
    assert len(chats) == CHATS == 30 and chats == make_chats()  # deterministic
    ids = [t.id for c in chats for t in c.turns]
    assert len(ids) == len(set(ids)) and ids != sorted(ids)  # hash ids: their order says nothing about chat or time order
    first = [c.turns[0].timestamp for c in chats]
    assert first != sorted(first)  # times are not in the order of the names
    assert len(chats[0].turns) > 16  # chat-00 has more than 8 notebook pages
    assert {c.workspace for c in chats} == {"w1", "w2"}
    queries = make_queries()
    assert len(queries) == 30
    assert {q.kind for q in queries} == {"exact", "shared", "nohit", "tie", "scope", "window", "limit", "notebook"}
    assert len({q.label() for q in queries}) == 30
