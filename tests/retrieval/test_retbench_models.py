"""The model-backed arms of the retrieval benchmark, against a fake llama-server that answers from fixed rules (C-434). No model file, no network.

Fake embedder: a 3-number vector = does the text contain "degree" / "lisbon" / "porto" (a text with none is the zero vector, cosine 0).
Fake reranker: the score of a document is how many of the query's words it contains.
"""

from __future__ import annotations

import json
import re
import threading
from array import array
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from margin_bench.retrieval import arms_dense
from margin_bench.retrieval.arms import Fts5Arm
from margin_bench.retrieval.arms_dense import (
    DenseArm,
    Embedder,
    HybridArm,
    RerankArm,
    passages,
    rrf,
    rrf_scores,
)
from margin_bench.retrieval.cache import VectorCache, key_of
from margin_bench.retrieval.llama import Client, LlamaError, LlamaServer, free_port
from margin_bench.retrieval.longmemeval import Question, Session, Turn, load
from margin_bench.retrieval.models import MODELS, ModelSpec

TINY = Path(__file__).resolve().parents[1] / "fixtures" / "lme_tiny.json"
FAKE = ModelSpec("fake", "fake.gguf", "embed")
FAKE_RERANK = ModelSpec("fake-rerank", "fake-rerank.gguf", "rerank")
WORDS = ("degree", "lisbon", "porto")


def vector(text: str) -> list[float]:
    return [1.0 if w in text.lower() else 0.0 for w in WORDS]


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/embeddings":
            data = [{"index": i, "embedding": vector(t)} for i, t in enumerate(body["input"])]
            reply: dict[str, object] = {"data": list(reversed(data))}  # out of order on purpose: the client must sort by index
        else:
            query = set(re.findall(r"[a-z]+", body["query"].lower()))
            results = [{"index": i, "relevance_score": float(len(query & set(re.findall(r"[a-z]+", d.lower()))))} for i, d in enumerate(body["documents"])]
            reply = {"results": list(reversed(results))}
        payload = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def client() -> Iterator[Client]:
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield Client(f"http://127.0.0.1:{server.server_port}")
    server.shutdown()
    server.server_close()


def questions() -> dict[str, Question]:
    return {q.id: q for q in load(TINY)}


def test_the_client_returns_one_vector_per_text_and_one_score_per_document_in_the_order_given(client: Client) -> None:
    assert client.embed(["a degree", "nothing", "porto lisbon"]) == [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 1.0]]
    assert client.rerank("what degree", ["a degree", "what", "zzz"]) == [1.0, 1.0, 0.0]


def test_the_cache_embeds_a_text_once_however_often_it_is_asked(client: Client, tmp_path: Path) -> None:
    embedder = Embedder(client, FAKE, VectorCache(tmp_path / "c.sqlite"))
    embedder.docs(["a degree", "a degree", "porto"])  # one repeat inside the call
    assert client.requests == 1
    embedder.docs(["porto", "a degree"])  # all cached
    assert client.requests == 1
    embedder.docs(["porto", "lisbon"])  # one new text
    assert client.requests == 2
    assert list(embedder.docs(["porto"])[0]) == [0.0, 0.0, 1.0]  # the third word of WORDS


def test_the_cache_key_depends_on_the_model_and_the_exact_text() -> None:
    assert key_of("m", "x") == key_of("m", "x") and key_of("m", "x") != key_of("n", "x") and key_of("m", "x") != key_of("m", "x ")


def test_passages_cut_user_turns_at_spaces_and_skip_the_assistant() -> None:
    session = Session("s", "d", (Turn("user", "aaa bbb ccc ddd eee", False), Turn("assistant", "never indexed", False), Turn("user", "", False), Turn("user", "z" * 25, False)))
    assert passages(session, 10) == ["aaa bbb", "ccc ddd", "eee", "z" * 10]  # "aaa bbb" is 7 characters; adding " ccc" would make 11; a 25-character word is cut to 10


def test_dense_ranks_the_session_whose_passage_is_closest_first_and_returns_every_document(client: Client, tmp_path: Path) -> None:
    q = questions()["q1"]  # the question holds "degree"; only answer_s1 does too
    arm = DenseArm(Embedder(client, FAKE, VectorCache(tmp_path / "c.sqlite")))
    arm.index(q)
    ranked = arm.rank(q)
    assert ranked[0] == "answer_s1" and sorted(ranked) == sorted(s.id for s in q.sessions)
    assert ranked == arm.rank(q)


def test_rrf_equals_the_hand_worked_scores() -> None:
    # lists [0,1,2] and [2,0], k=60:  0 -> 1/61+1/62,  1 -> 1/62,  2 -> 1/63+1/61.  0.032522 > 0.032266 > 0.016129
    assert rrf([[0, 1, 2], [2, 0]]) == [0, 2, 1]
    score = rrf_scores([[0, 1, 2], [2, 0]])
    assert score[0] == pytest.approx(1 / 61 + 1 / 62) and score[1] == pytest.approx(1 / 62) and score[2] == pytest.approx(1 / 63 + 1 / 61)
    assert rrf_scores([[5]], k=10) == {5: pytest.approx(1 / 11)}  # rank 1 and k 10 -> 1/11
    # depth 1 keeps only the first of each list: 0 and 2 tie on 1/61, and a tie goes to the smaller position
    assert rrf([[0, 1, 2], [2, 0]], depth=1) == [0, 2]
    assert rrf([]) == []


@pytest.mark.needs_margin
def test_hybrid_puts_what_both_lists_like_first_and_stays_complete(client: Client, tmp_path: Path) -> None:
    q = questions()["q1"]
    arm = HybridArm(Fts5Arm("user"), DenseArm(Embedder(client, FAKE, VectorCache(tmp_path / "c.sqlite"))))
    arm.index(q)
    ranked = arm.rank(q)
    assert ranked[0] == "answer_s1" and sorted(ranked) == sorted(s.id for s in q.sessions)


def test_the_reranker_reorders_only_the_head_and_leaves_the_rest(client: Client, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(arms_dense, "RERANK_DEPTH", 2)

    class Order:
        name = "fixed first stage"

        def index(self, question: Question) -> None:
            pass

        def positions(self, question: Question) -> list[int]:
            return [2, 1, 0]  # s3, s2, answer_s1

    q = questions()["q1"]  # the question: "What degree did I graduate with?"
    # head = positions 2 and 1 ("How long is a marathon?", "Plan a pasta dinner."): neither shares a word with the question, both score 0,
    # so the tie keeps the first stage's order and position 0 stays last
    assert RerankArm(Order(), client, FAKE_RERANK, "R4").positions(q) == [2, 1, 0]

    class Other(Order):
        def positions(self, question: Question) -> list[int]:
            return [1, 0, 2]  # head = "Plan a pasta dinner." (score 0) and the degree session (shares "i", "with", "degree": score 3)

    assert RerankArm(Other(), client, FAKE_RERANK, "R4").positions(q) == [0, 1, 2]  # the degree session jumps to the front; position 2 is outside the head


def test_the_server_command_is_cpu_only_and_avoids_margins_ports() -> None:
    server = LlamaServer(MODELS["bge-small"])
    command = server.command()
    assert command[command.index("-ngl") + 1] == "0" and "--embedding" in command and "--reranking" not in command
    assert LlamaServer(MODELS["jina-tiny"]).command().count("--reranking") == 1
    assert server.port not in {8123, 8124, 6026, 8888} and free_port() not in {8123, 8124, 6026, 8888}


def test_a_missing_model_file_is_a_clear_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MARGIN_BENCH_DATA", str(tmp_path))
    with pytest.raises(LlamaError, match="model file missing"), LlamaServer(MODELS["bge-small"]):
        pass


def test_normalised_vectors_make_the_dot_product_a_cosine() -> None:
    assert list(arms_dense.normalise([3.0, 4.0])) == pytest.approx([0.6, 0.8])
    assert arms_dense.dot(array("f", [0.6, 0.8]), array("f", [0.6, 0.8])) == pytest.approx(1.0)
    assert list(arms_dense.normalise([0.0, 0.0])) == [0.0, 0.0]


def test_a_passage_the_server_refuses_is_retried_shorter_and_counted(client: Client, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = client.embed

    def strict(texts: list[str]) -> list[list[float]]:
        if any(len(t) > 40 for t in texts):
            raise LlamaError("input is larger than the max context size")
        return real(texts)

    monkeypatch.setattr(client, "embed", strict)
    embedder = Embedder(client, FAKE, VectorCache(tmp_path / "c.sqlite"))
    vectors = embedder.docs(["a degree", "porto " + "x" * 100])  # the second text is 106 characters: 106 -> 53 -> 26, two cuts
    assert embedder.shortened == 2
    assert list(vectors[0]) == [1.0, 0.0, 0.0] and list(vectors[1]) == [0.0, 0.0, 1.0]  # the cut kept "porto", so the vector is still porto's


def test_hybrid_with_the_plain_bm25_fuses_its_matches_and_stays_complete(client: Client, tmp_path: Path) -> None:
    from margin_bench.retrieval.arms import OfficialBm25Arm

    q = questions()["q1"]
    arm = HybridArm(OfficialBm25Arm(), DenseArm(Embedder(client, FAKE, VectorCache(tmp_path / "c.sqlite"))), label="plain BM25")
    arm.index(q)
    ranked = arm.rank(q)
    assert "plain BM25" in arm.name and ranked[0] == "answer_s1" and sorted(ranked) == sorted(s.id for s in q.sessions)


def test_the_plain_bm25_names_only_documents_that_share_a_word_as_matches() -> None:
    from margin_bench.retrieval.arms import OfficialBm25Arm

    q = questions()["q1"]  # "What degree did I graduate with?": the degree session shares "degree", "I" and "with"; nobody else shares any
    arm = OfficialBm25Arm()
    arm.index(q)
    assert arm.matches(q) == [0]
    assert arm.positions(q)[0] == 0 and len(arm.positions(q)) == len(q.sessions)
