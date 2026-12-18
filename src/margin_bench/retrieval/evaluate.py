"""Run retrieval arms over LongMemEval-S and print the official metrics (C-434; docs/plans/memory-search-compare.md section 3b). Not part of pytest.

    uv run python -m margin_bench.retrieval.evaluate --per-type 3                       a small smoke run
    uv run python -m margin_bench.retrieval.evaluate                                    every question, all arms
    uv run python -m margin_bench.retrieval.evaluate --arms r0-user,bm25-official

The protocol follows the official script (src/retrieval/run_retrieval.py, eval_utils.py in the LongMemEval repository): abstention questions and
questions with no evidence on a user turn are not scored; k is 1, 3, 5, 10, 30, 50; recall_any, recall_all (all gold sessions, all or nothing) and ndcg_any.
Margin returns 8 results, so k = 8 is added. Questions are taken in file order, so a run is repeatable.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path

from margin_bench import margin
from margin_bench.retrieval import data_dir
from margin_bench.retrieval.arms import TOP, Arm, Fts5Arm, OfficialBm25Arm
from margin_bench.retrieval.arms_dense import DenseArm, Embedder, HybridArm, RerankArm
from margin_bench.retrieval.cache import VectorCache
from margin_bench.retrieval.llama import Client, LlamaServer
from margin_bench.retrieval.longmemeval import Question, stream
from margin_bench.retrieval.models import MODELS
from margin_bench.retrieval.scoring import mean, ndcg_any, recall_all, recall_any, reciprocal_rank

KS = (1, 3, 5, 10, 30, 50)
SHOWN = (5, 10)  # the columns printed per question type; the full table is written for k in KS + (TOP,)



ARM_NAMES = (
    "r0-user", "r0-both", "bm25-official",
    "r1-bge", "r1-nomic", "r2-bge", "r2-nomic", "r2-bm25-bge", "r2-bm25-nomic", "r3-bge-jina", "r3-nomic-jina", "r4-jina",
    "r3-bge-bgerr", "r4-bgerr",
)  # fmt: skip


class Arms:
    """Builds the named arms; the model servers they need are started once and stopped when this object is closed."""

    def __init__(self, threads: int = 4) -> None:
        self.stack = ExitStack()
        self.threads = threads
        self._clients: dict[str, Client] = {}
        self._embedders: dict[str, Embedder] = {}

    def client(self, key: str) -> Client:
        if key not in self._clients:
            self._clients[key] = self.stack.enter_context(LlamaServer(MODELS[key], threads=self.threads)).client
        return self._clients[key]

    def embedder(self, key: str) -> Embedder:
        if key not in self._embedders:
            cache = VectorCache(data_dir() / "cache" / f"{key}.sqlite")
            self.stack.callback(cache.close)
            self._embedders[key] = Embedder(self.client(key), MODELS[key], cache)
        return self._embedders[key]

    def make(self, name: str) -> Arm:
        embed = {"bge": "bge-small", "nomic": "nomic"}
        rerank = {"jina": "jina-tiny", "bgerr": "bge-reranker"}
        parts = name.split("-")
        if name == "r0-user":
            return Fts5Arm("user")
        if name == "r0-both":
            return Fts5Arm("both")
        if name == "bm25-official":
            return OfficialBm25Arm()
        if parts[0] == "r1" and parts[1] in embed:
            return DenseArm(self.embedder(embed[parts[1]]))
        if parts[0] == "r2" and len(parts) == 3 and parts[1] == "bm25" and parts[2] in embed:
            return HybridArm(OfficialBm25Arm(), DenseArm(self.embedder(embed[parts[2]])), label="plain BM25")
        if parts[0] == "r2" and parts[1] in embed:
            return HybridArm(Fts5Arm("user"), DenseArm(self.embedder(embed[parts[1]])))
        if parts[0] == "r3" and len(parts) == 3 and parts[1] in embed and parts[2] in rerank:
            hybrid = HybridArm(Fts5Arm("user"), DenseArm(self.embedder(embed[parts[1]])))
            return RerankArm(hybrid, self.client(rerank[parts[2]]), MODELS[rerank[parts[2]]], f"R3 {hybrid.name}, reranked")
        if parts[0] == "r4" and len(parts) == 2 and parts[1] in rerank:
            return RerankArm(Fts5Arm("user"), self.client(rerank[parts[1]]), MODELS[rerank[parts[1]]], "R4 FTS5, reranked")
        raise SystemExit(f"unknown arm {name!r}; choose from: {', '.join(ARM_NAMES)}")

    def close(self) -> None:
        self.stack.close()


def pick(questions: Iterable[Question], per_type: int | None, limit: int | None = None) -> Iterator[Question]:
    seen: dict[str, int] = defaultdict(int)
    taken = 0
    for q in questions:
        if limit is not None and taken >= limit:
            return
        if per_type is not None:
            if not q.paper_scored() or seen[q.type] >= per_type:
                continue
            seen[q.type] += 1
        taken += 1
        yield q


class Row:
    def __init__(self, qid: str, kind: str, any_: dict[int, Fraction], all_: dict[int, Fraction], ndcg: dict[int, float], rr: Fraction, seconds: float) -> None:
        self.qid, self.kind, self.any_, self.all_, self.ndcg, self.rr, self.seconds = qid, kind, any_, all_, ndcg, rr, seconds


class Counts:
    """What the official protocol leaves out, counted while the questions go by."""

    def __init__(self) -> None:
        self.questions = self.abstention = self.no_user_evidence = 0


def evaluate_many(arms: Sequence[Arm], questions: Iterable[Question]) -> tuple[dict[str, list[Row]], Counts]:
    """One pass over the questions for every arm (a question is indexed once per arm and then dropped)."""
    rows: dict[str, list[Row]] = {arm.name: [] for arm in arms}
    counts = Counts()
    ks = (*KS, TOP)
    for q in questions:
        counts.questions += 1
        if q.abstention:
            counts.abstention += 1
        elif not q.user_evidence():
            counts.no_user_evidence += 1
        if not q.paper_scored():
            continue
        gold = q.paper_gold()
        for arm in arms:
            arm.index(q)
            start = time.perf_counter()
            ranked = arm.rank(q)
            seconds = time.perf_counter() - start
            rows[arm.name].append(
                Row(q.id, q.type, {k: recall_any(ranked, gold, k) for k in ks}, {k: recall_all(ranked, gold, k) for k in ks}, {k: ndcg_any(ranked, gold, k) for k in ks}, reciprocal_rank(ranked, gold, 10), seconds)
            )
    return rows, counts


def _cells(rows: list[Row]) -> str:
    cells = [f"{float(mean([r.any_[k] for r in rows])):.3f}/{float(mean([r.all_[k] for r in rows])):.3f}/{sum(r.ndcg[k] for r in rows) / len(rows):.3f}" for k in SHOWN]
    return f"{len(rows):>4}  " + "  ".join(f"{c:>17}" for c in cells)


def table(rows: list[Row]) -> list[str]:
    by_type: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        by_type[r.kind].append(r)
    head = f"{'type':27}{'n':>4}  " + "  ".join(f"{'any/all/ndcg@' + str(k):>17}" for k in SHOWN)
    lines = [head]
    lines += [f"{kind:27}{_cells(by_type[kind])}" for kind in sorted(by_type)]
    lines.append(f"{'ALL scored':27}{_cells(rows)}")
    return lines


def report(arm: Arm, questions: Iterable[Question], timing: bool = True) -> str:
    return reports([arm], questions, timing)


def dump(path: Path, by_arm: dict[str, list[Row]]) -> None:
    """One JSON line per (arm, question) with every score, so a later analysis (per type, paired differences) needs no rerun."""
    with path.open("w", encoding="utf-8") as out:
        for arm, rows in by_arm.items():
            for r in rows:
                record = {"arm": arm, "id": r.qid, "type": r.kind, "any": {k: float(v) for k, v in r.any_.items()},
                          "all": {k: float(v) for k, v in r.all_.items()}, "ndcg": r.ndcg}
                out.write(json.dumps(record) + "\n")


def reports(arms: Sequence[Arm], questions: Iterable[Question], timing: bool = True, dump_to: Path | None = None) -> str:
    by_arm, counts = evaluate_many(arms, questions)
    if dump_to is not None:
        dump(dump_to, by_arm)
    blocks: list[str] = []
    for arm in arms:
        rows = by_arm[arm.name]
        out = [f"== {arm.name}", f"scored {len(rows)} of {counts.questions}; left out like the paper: {counts.abstention} abstention, {counts.no_user_evidence} with no evidence on a user turn"]
        out += table(rows)
        out.append("ALL scored, by k:  " + "   ".join(f"k={k}: {float(mean([r.any_[k] for r in rows])):.3f}/{float(mean([r.all_[k] for r in rows])):.3f}/{sum(r.ndcg[k] for r in rows) / len(rows):.3f}" for k in sorted((*KS, TOP))))
        out.append("(each cell is recall_any / recall_all / ndcg_any; k=8 is what Margin returns)")
        if timing:  # the one line that differs between two runs
            times = sorted(r.seconds for r in rows)
            out.append(f"query time p50 {times[len(times) // 2] * 1000:.2f} ms")
        blocks.append("\n".join(out))
    return "\n\n".join(blocks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("s", "m"), default="s", help="LongMemEval-S (about 50 sessions per question) or M (about 500)")
    parser.add_argument("--file", type=Path, default=None)
    parser.add_argument("--per-type", type=int, default=None, help="the first N scored questions of each type (smoke run)")
    parser.add_argument("--limit", type=int, default=None, help="the first N questions in file order")
    parser.add_argument("--arms", default="r0-user,r0-both,bm25-official", help="comma list from: " + ", ".join(ARM_NAMES))
    parser.add_argument("--dump", type=Path, default=None, help="also write every (arm, question) score to this JSON-lines file")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for each model server")
    parser.add_argument("--margin-repo", type=Path, default=None, help="a Margin checkout (default: $MARGIN_REPO); the FTS5 arms read its chatstore.fts_files")
    args = parser.parse_args()
    if args.margin_repo is not None:
        os.environ[margin.REPO_ENV] = str(args.margin_repo)
    path = args.file or data_dir() / "longmemeval" / f"longmemeval_{args.split}_cleaned.json"
    factory = Arms(args.threads)
    try:
        arms = [factory.make(name) for name in args.arms.split(",")]
        print("\n".join(f"{key}: {value}" for key, value in margin.provenance().items()))  # the Margin commit the FTS5 arms ran on
        print(reports(arms, pick(stream(path), args.per_type, args.limit), dump_to=args.dump))
    finally:
        factory.close()


if __name__ == "__main__":
    main()
