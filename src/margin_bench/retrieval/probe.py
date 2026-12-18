"""How fast is each model on this CPU? (C-434, plan slice 3). Measures, prints, and changes nothing else.

    uv run python -m margin_bench.retrieval.probe                 embedders on 1000 passages, rerankers on 20 questions x 30 documents
"""

from __future__ import annotations

import argparse
import tempfile
import time
from itertools import islice
from pathlib import Path

from margin_bench.retrieval import data_dir
from margin_bench.retrieval.arms import Fts5Arm
from margin_bench.retrieval.arms_dense import RERANK_DEPTH, DenseArm, Embedder, passages
from margin_bench.retrieval.cache import VectorCache
from margin_bench.retrieval.llama import LlamaServer
from margin_bench.retrieval.longmemeval import stream
from margin_bench.retrieval.models import MODELS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passages", type=int, default=1000)
    parser.add_argument("--rerank-questions", type=int, default=20)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--only", choices=("embed", "rerank", "dense"), default=None)
    args = parser.parse_args()
    path = data_dir() / "longmemeval" / "longmemeval_s_cleaned.json"
    questions = [q for q in islice(stream(path), 60) if q.paper_scored()]
    for key in () if args.only not in (None, "embed") else ("bge-small", "nomic"):
        spec = MODELS[key]
        texts = [p for q in questions for s in q.sessions for p in passages(s, spec.chunk_chars)][: args.passages]
        with LlamaServer(spec, threads=args.threads) as server, tempfile.TemporaryDirectory() as tmp:
            embedder = Embedder(server.client, spec, VectorCache(Path(tmp) / "c.sqlite"))
            start = time.perf_counter()
            vectors = embedder.docs(texts)
            seconds = time.perf_counter() - start
            chars = sum(len(t) for t in texts)
            print(f"{key}: {len(texts)} passages ({chars / len(texts):.0f} chars avg) in {seconds:.1f} s = {len(texts) / seconds:.1f} passages/s, {len(vectors[0])} dims")
    first = questions[: args.rerank_questions]
    fts = Fts5Arm("user")
    for key in () if args.only not in (None, "rerank") else ("jina-tiny", "bge-reranker"):
        spec = MODELS[key]
        with LlamaServer(spec, threads=args.threads) as server:
            times: list[float] = []
            for q in first:
                fts.index(q)
                head = fts.positions(q)[:RERANK_DEPTH]
                docs = [" ".join(t.content for t in q.sessions[i].turns if t.role == "user")[: spec.doc_chars] or " " for i in head]
                start = time.perf_counter()
                server.client.rerank(q.text, docs)
                times.append(time.perf_counter() - start)
            times.sort()
            print(f"{key}: {len(first)} questions x {RERANK_DEPTH} docs: p50 {times[len(times) // 2]:.2f} s, p95 {times[int(len(times) * 0.95)]:.2f} s per question")
    # a sanity check of the dense arm: 20 questions, is the gold session near the top?
    spec = MODELS["bge-small"]
    if args.only not in (None, "dense"):
        return
    with LlamaServer(spec, threads=args.threads) as server, tempfile.TemporaryDirectory() as tmp:
        dense = DenseArm(Embedder(server.client, spec, VectorCache(Path(tmp) / "c.sqlite")))
        hits = 0
        start = time.perf_counter()
        for q in first:
            dense.index(q)
            hits += bool(q.paper_gold() & set(dense.rank(q)[:5]))
        print(f"bge-small dense, {len(first)} questions: gold in top 5 for {hits}; {time.perf_counter() - start:.0f} s including indexing")


if __name__ == "__main__":
    main()
