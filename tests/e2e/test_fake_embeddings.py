"""The fake llama-server's embedding endpoint (C-445 S6 (a)): `POST /v1/embeddings` as llama-server's embedding server answers it, vectors from a hash of the words.
Offline, deterministic: the same text always gives the same vector, a text that shares words with another is closer to it than an unrelated one."""

from __future__ import annotations

import json
import math
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest

from margin_bench.e2e.fake_embed import EMBED_DIM, embed_text
from margin_bench.e2e.fake_llama import FakeLlama
from margin_bench.e2e.procs import pick_port
from margin_bench.e2e.scripted import Script
from margin_bench.retrieval.llama import Client


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


@pytest.fixture
def server(tmp_path: Path) -> Iterator[tuple[str, Path]]:
    log = tmp_path / "requests.jsonl"
    port = pick_port()
    fake = FakeLlama(port, 4096, Script(), log)
    thread = threading.Thread(target=fake.http.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", log
    finally:
        fake.http.shutdown()
        fake.http.server_close()
        thread.join(5)


def test_the_vector_is_a_fixed_dimension_unit_vector_and_the_same_text_gives_the_same_vector():
    first = embed_text("the cat sat")

    assert len(first) == EMBED_DIM == 384
    assert math.isclose(dot(first, first), 1.0, rel_tol=1e-9)
    assert embed_text("the cat sat") == first


def test_word_order_case_and_punctuation_do_not_matter_but_the_words_do():
    assert embed_text("Cat, sat the!") == embed_text("the cat sat")
    assert embed_text("the cat sat") != embed_text("the dog sat")


def test_shared_words_give_a_larger_cosine_than_none():
    cat_dog, cat_bird, fish_tree = embed_text("cat dog"), embed_text("cat bird"), embed_text("fish tree")

    assert math.isclose(dot(cat_dog, cat_bird), 0.5, abs_tol=1e-9)  # one of two words shared, no bucket collision between these words
    assert math.isclose(dot(cat_dog, fish_tree), 0.0, abs_tol=1e-9)


def test_a_text_with_no_words_still_gets_a_unit_vector():
    empty = embed_text("   ")

    assert len(empty) == EMBED_DIM
    assert math.isclose(dot(empty, empty), 1.0, rel_tol=1e-9)


def test_the_endpoint_answers_one_row_per_input_in_llama_servers_shape(server: tuple[str, Path]):
    url, _ = server
    request = urllib.request.Request(url + "/v1/embeddings", json.dumps({"input": ["cat dog", "fish tree"]}).encode(), {"content-type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as reply:
        body = json.loads(reply.read())

    assert body["object"] == "list"
    assert [row["index"] for row in body["data"]] == [0, 1]
    assert all(row["object"] == "embedding" for row in body["data"])
    assert body["data"][0]["embedding"] == embed_text("cat dog")
    assert body["data"][1]["embedding"] == embed_text("fish tree")
    assert body["usage"]["prompt_tokens"] == 4


def test_a_single_string_input_is_one_row(server: tuple[str, Path]):
    url, _ = server
    request = urllib.request.Request(url + "/v1/embeddings", json.dumps({"input": "cat dog"}).encode(), {"content-type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as reply:
        body = json.loads(reply.read())

    assert [row["embedding"] for row in body["data"]] == [embed_text("cat dog")]


def test_the_benchmarks_own_client_reads_it_and_every_request_is_logged(server: tuple[str, Path]):
    url, log = server

    vectors = Client(url).embed(["cat dog", "cat bird"])

    assert vectors == [embed_text("cat dog"), embed_text("cat bird")]
    assert [json.loads(line) for line in log.read_text().splitlines()] == [{"input": ["cat dog", "cat bird"]}]


def test_a_request_without_input_is_refused(server: tuple[str, Path]):
    url, _ = server
    request = urllib.request.Request(url + "/v1/embeddings", json.dumps({"nothing": 1}).encode(), {"content-type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(request, timeout=10)

    assert error.value.code == 400
