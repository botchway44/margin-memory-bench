"""The hybrid re-ranker behind the proxy (C-434, slice S4): exact hand-checked fused orders for both routes, one `index` per conversation, nothing embedded when
re-ranking is off. A scripted store and a fake embedder with fixed vectors; no model runs."""

from __future__ import annotations

import json
from fractions import Fraction

import pytest

from margin_bench.e2e.hybrid import Hybrid
from margin_bench.e2e.procs import LivePortRefused
from margin_bench.e2e.storeread import StoreReader

from .fake_store import PAGE_EXTRAS, FakeDense, FakeStore, exchange
from .test_proxy import request

K = 60
NOTEBOOK = "/api/notebook?conv=c1&what=search&q=alpha"
MESSAGES = "/api/search/messages?q=alpha&scope=c1&limit=200"
VECTORS: dict[str, tuple[float, float]] = {
    "page one text": (1.0, 0.0), "page two text": (0.8, 0.6), "page three text": (0.6, 0.8), "page four text": (0.0, 1.0),
    "msg one": (1.0, 0.0), "msg two": (0.9, 0.4358898943540674), "msg three": (0.8, 0.6), "msg four": (0.6, 0.8), "msg five": (0.0, 1.0),
    "elsewhere": (1.0, 0.0),  # a chat of another workspace that matches the question best: it must never reach the c1 search
}


def dense() -> FakeDense:
    return FakeDense(VECTORS, {"alpha": (1.0, 0.0)})


def score(*ranks: int) -> float:
    return round(float(sum(Fraction(1, K + r) for r in ranks)), 6)


def body_of(raw: bytes) -> dict[str, object]:
    loaded: object = json.loads(raw.split(b"\r\n\r\n", 1)[1])
    assert isinstance(loaded, dict)
    return loaded


def get(hybrid: Hybrid, target: str) -> bytes:
    return exchange(hybrid.proxy.port, request(hybrid.proxy.port, "GET", target))


def test_notebook_search_is_fused_with_the_dense_ranking() -> None:
    """Pages: the word search finds [3, 1]; the cosine order of ALL pages is [1, 2, 3, 4] (cos 1, .8, .6, 0).
    page 1 = 1/61 (dense 1st) + 1/62 (words 2nd); page 3 = 1/61 (words 1st) + 1/63 (dense 3rd); page 2 = 1/62; page 4 = 1/64. Order 1, 3, 2, 4."""
    with FakeStore() as store, Hybrid(store.url, dense()) as hybrid:
        reply = body_of(get(hybrid, NOTEBOOK))
    assert reply["found"] == [
        {"page": 1, "score": score(1, 2), "snippet": "snip one"},
        {"page": 3, "score": score(1, 3), "snippet": "snip three"},
        {"page": 2, "score": score(2), "snippet": "page two text"},  # a page the word search missed: a one-line snippet from its text
        {"page": 4, "score": score(4), "snippet": "page four text"},
    ]
    assert reply["episodes"] == [{"ep": 1}]  # the other half of the reply is the store's own


def test_message_search_is_fused_and_keeps_the_shape() -> None:
    """Messages in the asking chat's workspace (c1, c2; not c3, not tool or synthetic ones): cosine order m1 m2 m3 m4 m5. Words: [m4, m2, chat c2].
    m2 = 1/62 + 1/62; m4 = 1/61 + 1/64; m1 = 1/61; chat c2 = 1/63 and m3 = 1/63 tie (the words' list wins); m5 = 1/65."""
    with FakeStore() as store, Hybrid(store.url, dense()) as hybrid:
        reply = body_of(get(hybrid, MESSAGES))
    items = reply["items"]
    assert isinstance(items, list)
    assert [(i["kind"], i["id"], i["score"]) for i in items] == [
        ("message", "m2", score(2, 2)), ("message", "m4", score(1, 4)), ("message", "m1", score(1)),
        ("chat", "c2", score(3)), ("message", "m3", score(3)), ("message", "m5", score(5)),
    ]
    assert [i["snippet"] for i in items][:2] == ["[two]", "[four]"]  # the store's own marked snippets stay
    made = items[2]
    assert isinstance(made, dict) and made == {"id": "m1", "convId": "c1", "kind": "message", "role": "user", "timestamp": 1000, "snippet": "msg one", "score": score(1)}
    assert set(made) == set(items[0]) if isinstance(items[0], dict) else False  # the same fields as a store hit
    assert reply["nextCursor"] is None and reply["hasMore"] is False


def test_message_search_honours_limit_and_the_time_range() -> None:
    with FakeStore() as store, Hybrid(store.url, dense()) as hybrid:
        top = body_of(get(hybrid, MESSAGES.replace("limit=200", "limit=3")))
        late = body_of(get(hybrid, MESSAGES + "&from=1500"))  # m1 (1000) is out of the range
    assert [i["id"] for i in top["items"]] == ["m2", "m4", "m1"] if isinstance(top["items"], list) else False
    ids = [i["id"] for i in late["items"]] if isinstance(late["items"], list) else []
    assert "m1" not in ids and ids[:2] == ["m2", "m4"]


def test_other_routes_and_forms_pass_through_even_with_reranking_on() -> None:
    fake = dense()
    targets = ["/api/notebook?conv=c1&what=index", "/api/notebook?conv=c1&what=page&page=2", "/api/plain", MESSAGES + "&group=chat", MESSAGES + "&cursor=abc"]
    for target in targets:
        with FakeStore() as store:
            want = exchange(store.port, request(store.port, "GET", target))
        with FakeStore() as store, Hybrid(store.url, fake) as hybrid:
            assert get(hybrid, target) == want, target
            assert hybrid.report()["replies_reranked"] == 0
    assert fake.query_calls == 0 and fake.docs_calls == 0


@pytest.mark.parametrize("target", [NOTEBOOK, MESSAGES])
@pytest.mark.parametrize("junk", [b"not json at all", b'{"unexpected": 1}', b'{"found": "text", "items": 3}', b"[1, 2]"])
def test_a_reply_that_is_not_the_expected_shape_is_left_alone(target: str, junk: bytes) -> None:
    with FakeStore() as store:
        store.search_reply = junk
        want = exchange(store.port, request(store.port, "GET", target))
    with FakeStore() as store, Hybrid(store.url, dense()) as hybrid:
        store.search_reply = junk
        assert get(hybrid, target) == want
        assert hybrid.report()["replies_kept"] == 1 and hybrid.report()["replies_reranked"] == 0


def test_index_runs_once_per_conversation() -> None:
    fake = dense()
    with FakeStore() as store, Hybrid(store.url, fake) as hybrid:
        assert hybrid.index_store() == 3
        calls = fake.docs_calls
        assert hybrid.index_store() == 0 and hybrid.index.index("c1") is False
        get(hybrid, NOTEBOOK)
        get(hybrid, MESSAGES)
    assert hybrid.index.indexed == ["c1", "c2", "c3"]
    assert calls == 3 and fake.docs_calls == 3  # one embedding call per chat, none after; queries embedded only the question
    assert hybrid.index.late == 0 and fake.query_calls == 2
    assert len(fake.texts) == 18  # 4 pages in each of 3 chats (the scripted store gives every chat the same pages) + 2 + 3 + 1 readable messages, each once


def test_a_page_is_embedded_as_the_persons_words_plus_the_answers_and_nothing_else() -> None:
    fake = dense()
    fake.vectors["page two text an answer"] = (0.8, 0.6)
    extras = {2: "\n## Thinking\nSECRET REASONING\n\n## Answer\nan answer\n\n## Tool call: web_search\n{}\n\n## Tool result\nTOOL OUTPUT\n"}
    with FakeStore() as store, Hybrid(store.url, fake) as hybrid:
        PAGE_EXTRAS.update(extras)
        try:
            hybrid.index_store()
        finally:
            PAGE_EXTRAS.clear()
    assert "page two text an answer" in fake.texts
    assert not any("SECRET" in t or "TOOL OUTPUT" in t or "web_search" in t for t in fake.texts)


def test_a_text_that_appears_after_index_is_embedded_when_a_query_needs_it() -> None:
    fake = dense()
    fake.vectors["msg six"] = (0.3, 0.9539392014169457)
    with FakeStore() as store, Hybrid(store.url, fake) as hybrid:
        hybrid.index_store()
        store.messages.append({"id": "m6", "convId": "c1", "role": "user", "content": "msg six", "timestamp": 9000})
        reply = body_of(get(hybrid, MESSAGES))
    assert hybrid.index.late == 1 and fake.texts.count("msg six") == 1
    assert "m6" in [i["id"] for i in reply["items"]] if isinstance(reply["items"], list) else False


def test_with_reranking_off_nothing_is_embedded_and_the_replies_are_the_stores() -> None:
    fake = dense()
    for target in (NOTEBOOK, MESSAGES):
        with FakeStore() as store:
            want = exchange(store.port, request(store.port, "GET", target))
        with FakeStore() as store, Hybrid(store.url, fake, rerank=False) as hybrid:
            assert hybrid.index_store() == 0
            assert get(hybrid, target) == want
    assert fake.docs_calls == 0 and fake.query_calls == 0 and fake.texts == []


@pytest.mark.parametrize("port", (8123, 8124, 6026, 8888))
def test_the_hybrid_parts_refuse_live_ports(port: int) -> None:
    with pytest.raises(LivePortRefused):
        Hybrid(f"http://127.0.0.1:{port}", dense())
    with pytest.raises(LivePortRefused):
        StoreReader(port)
