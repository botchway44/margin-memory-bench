"""Lost in the Middle (Liu et al. 2023, MIT), retrieval only: does the search return the gold passage?

The 20-document NaturalQuestions files put the one gold passage at position 0, 4, 9, 14 or 19 of the same 2 655 questions. Two settings, FTS5 and hybrid (and dense, for reference):

    per-question  the question's own 20 passages are the corpus (as in the paper)
    pooled        every distinct passage of every question is one corpus (about 50 000 passages), the question must find its gold among all of them

Metric: recall@k (k = 1, 3, 8) of the gold passage. Gold position cannot matter to a search, so the by-position tables are a CONTROL for the harness: they must come out flat.

    uv run python -m margin_bench.longctx.litm --out docs/results/litm-retrieval-2026-12-23     (needs MARGIN_REPO, and llama-server for bge-small)
    uv run python -m margin_bench.longctx.litm --report docs/results/litm-retrieval-2026-12-23  rebuilds the tables from raw/ with no model
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import subprocess
import time
from dataclasses import dataclass, replace
from pathlib import Path

from margin_bench import margin
from margin_bench.longctx.common import (
    ARMS,
    DEPTH,
    KS,
    DepthFts5Arm,
    FastDenseArm,
    gold_rank,
    group_by,
    int_field,
    rank_arms,
    rank_of,
    read_jsonl_gz,
    table_row,
    write_jsonl_gz,
)
from margin_bench.retrieval import data_dir
from margin_bench.retrieval.arms_dense import Embedder, passages, rrf
from margin_bench.retrieval.cache import VectorCache
from margin_bench.retrieval.llama import LlamaServer
from margin_bench.retrieval.longmemeval import Question, Session, Turn
from margin_bench.retrieval.models import MODELS

POSITIONS = (0, 4, 9, 14, 19)
FILE = "nq-open-20_total_documents_gold_at_{p}.jsonl.gz"
Passage = tuple[str, str]  # (title, text)


@dataclass(frozen=True)
class Item:
    index: int  # the question's line number in the file; the same question has the same index in all five files
    text: str
    passages: tuple[Passage, ...]
    gold: int  # position of the gold passage in the file


def load(path: Path, position: int, limit: int | None = None) -> list[Item]:
    """Read one gold-position file, strictly: 20 passages, exactly one `isgold`, at the position the file name says."""
    items: list[Item] = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if limit is not None and index >= limit:
                break
            record = json.loads(line)
            ctxs = record["ctxs"]
            gold = [i for i, c in enumerate(ctxs) if c["isgold"]]
            if len(ctxs) != 20 or gold != [position]:
                raise ValueError(f"{path.name} line {index}: expected 20 passages with the gold at {position}, got {len(ctxs)} and {gold}")
            items.append(Item(index, str(record["question"]), tuple((str(c["title"]), str(c["text"])) for c in ctxs), position))
    return items


def passage_text(passage: Passage) -> str:
    return f"{passage[0]}\n{passage[1]}"


def digest(passage: Passage) -> str:
    return hashlib.sha1(passage_text(passage).encode()).hexdigest()


def as_question(qid: str, text: str, docs: list[str], gold: frozenset[str] = frozenset()) -> Question:
    sessions = tuple(Session(str(i), "", (Turn("user", d, False),)) for i, d in enumerate(docs))
    return Question(qid, "nq", text, "", "", False, gold, sessions)


def score_row(mode: str, position: int, index: int, ranked: dict[str, list[int]], gold: int) -> dict[str, object]:
    return {"mode": mode, "pos": position, "q": index, "rank": {arm: gold_rank(ranked[arm], [gold]) for arm in ARMS}}


def prewarm(embedder: Embedder, texts: list[str], chunk_chars: int) -> float:
    """Embed every piece once, in large slices, printing progress. Returns the seconds spent."""
    pieces = list(dict.fromkeys(p for t in texts for p in _pieces(t, chunk_chars)))
    start = time.perf_counter()
    for at in range(0, len(pieces), 2000):
        embedder.docs(pieces[at : at + 2000])
        done = min(at + 2000, len(pieces))
        print(f"  embedded {done}/{len(pieces)} passages, {time.perf_counter() - start:.0f}s", flush=True)
    return time.perf_counter() - start


def _pieces(text: str, chunk_chars: int) -> list[str]:
    return passages(Session("", "", (Turn("user", text, False),)), chunk_chars)


def per_question(items: list[Item], position: int, fts: DepthFts5Arm, dense: FastDenseArm) -> list[dict[str, object]]:
    rows = []
    for item in items:
        q = as_question(f"q{item.index}", item.text, [passage_text(p) for p in item.passages])
        fts.index(q)
        dense.index(q)
        rows.append(score_row("per-question", position, item.index, rank_arms(fts, dense, q), item.gold))
    return rows


def pool_of(items: list[Item]) -> tuple[list[str], dict[str, int]]:
    """The distinct passages of the file in first-seen order, and each one's position by digest."""
    texts: list[str] = []
    at: dict[str, int] = {}
    for item in items:
        for passage in item.passages:
            d = digest(passage)
            if d not in at:
                at[d] = len(texts)
                texts.append(passage_text(passage))
    return texts, at


def pooled(files: dict[int, list[Item]], embedder: Embedder, progress: bool = True) -> list[dict[str, object]]:
    """Per position file: one FTS5 index over its pool. The dense ranking does not depend on the order of the pool, so it is scored once (on the first file) and reused through digests."""
    rows: list[dict[str, object]] = []
    dense_hashes: dict[int, list[str]] = {}
    first = True
    for position, items in files.items():
        texts, at = pool_of(items)
        pool = as_question("pool", "", texts)
        fts = DepthFts5Arm()
        fts.index(pool)
        if first:
            dense = FastDenseArm(embedder)
            dense.index(pool)
            start = time.perf_counter()
            for item in items:
                dense_hashes[item.index] = [digest_of_text(texts[i]) for i in dense.top(item.text)]
                if progress and item.index % 500 == 0:
                    print(f"  pooled dense q{item.index} {time.perf_counter() - start:.0f}s", flush=True)
            first = False
        by_text = {digest_of_text(t): i for i, t in enumerate(texts)}
        for item in items:
            query = replace(pool, text=item.text)
            lexical = fts.matches(query)
            semantic = [by_text[h] for h in dense_hashes[item.index]]
            ranked = {"fts5": lexical[:DEPTH], "dense": semantic, "hybrid": rrf([lexical, semantic])}
            rows.append(score_row("pooled", position, item.index, ranked, at[digest(item.passages[item.gold])]))
        if progress:
            print(f"  pooled position {position}: pool of {len(texts)} passages done", flush=True)
    return rows


def digest_of_text(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()


# ---------------------------------------------------------------- tables


def cluster_q(row: dict[str, object]) -> str:
    return str(int_field(row, "q"))


def tables(rows: list[dict[str, object]]) -> str:
    from margin_bench.longctx.common import PAIRED_HEAD

    out: list[str] = []
    pooled_rows = [r for r in rows if r["mode"] == "pooled"]
    if pooled_rows:
        p = table_row("pooled index, all five positions", pooled_rows, 8, cluster_q)
        out += ["## Primary comparison (fixed before the run): pooled index, recall@8, hybrid against FTS5, all five gold positions together", "", PAIRED_HEAD, p, ""]
    for mode in ("pooled", "per-question"):
        sub = [r for r in rows if r["mode"] == mode]
        if not sub:
            continue
        out += [f"## {mode} index: recall@k, all gold positions together (n counts question x position)", "", PAIRED_HEAD]
        out += [table_row(f"k={k}", sub, k, cluster_q) for k in KS]
        out.append("")
        for k in KS:
            out += [f"### {mode} index, recall@{k} by gold position", "", PAIRED_HEAD]
            for position, group in group_by(sub, lambda r: r["pos"]).items():
                out.append(table_row(f"gold at {position}", group, k, cluster_q))
            spread = []
            for arm in ARMS:
                by_pos = [sum(1 for r in g if 0 < rank_of(r, arm) <= k) / len(g) for g in group_by(sub, lambda r: r["pos"]).values()]
                spread.append(f"{arm} {100 * (max(by_pos) - min(by_pos)):.2f}")
            out += ["", "Spread between the best and the worst gold position (points): " + ", ".join(spread), ""]
    return "\n".join(out)


def checksums(folder: Path) -> str:
    lines = []
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  ./{path.relative_to(folder).as_posix()}")
    return "\n".join(lines) + "\n"


def server_version() -> str:
    done = subprocess.run(["llama-server", "--version"], capture_output=True, text=True, check=False)
    return (done.stderr + done.stdout).strip().splitlines()[-1] if (done.stderr + done.stdout).strip() else "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", action="store_true", help="only rebuild the tables from raw/ (no model, no Margin)")
    parser.add_argument("--limit", type=int, default=None, help="the first N questions of each file (smoke run)")
    parser.add_argument("--positions", default=",".join(map(str, POSITIONS)))
    parser.add_argument("--modes", default="per-question,pooled")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--margin-repo", type=Path, default=None)
    args = parser.parse_args()
    raw = args.out / "raw" / "litm.scores.jsonl.gz"
    if args.report:
        rows = read_jsonl_gz(raw)
        (args.out / "tables.md").write_text(tables(rows), encoding="utf-8")
        (args.out / "SHA256SUMS").write_text(checksums(args.out), encoding="utf-8")
        return
    if args.margin_repo is not None:
        os.environ[margin.REPO_ENV] = str(args.margin_repo)
    root = data_dir() / "lost-in-the-middle" / "qa_data" / "20_total_documents"
    positions = [int(p) for p in args.positions.split(",")]
    files = {p: load(root / FILE.format(p=p), p, args.limit) for p in positions}
    questions = {tuple(i.text for i in items) for items in files.values()}
    if len(questions) != 1:
        raise SystemExit("the position files do not hold the same questions in the same order")
    modes = args.modes.split(",")
    timing: dict[str, float] = {}
    rows: list[dict[str, object]] = []
    with LlamaServer(MODELS["bge-small"], threads=args.threads) as server:
        cache = VectorCache(data_dir() / "cache" / "litm-bge-small.sqlite")
        embedder = Embedder(server.client, MODELS["bge-small"], cache)
        chunk = MODELS["bge-small"].chunk_chars
        every = list(dict.fromkeys(t for items in files.values() for it in items for t in (passage_text(p) for p in it.passages)))
        print(f"{len(every)} distinct passages to embed", flush=True)
        timing["embed_seconds"] = prewarm(embedder, every, chunk)
        if "per-question" in modes:
            start = time.perf_counter()
            fts, dense = DepthFts5Arm(), FastDenseArm(embedder)
            for p, items in files.items():
                rows += per_question(items, p, fts, dense)
                print(f"per-question position {p} done {time.perf_counter() - start:.0f}s", flush=True)
            timing["per_question_seconds"] = time.perf_counter() - start
        if "pooled" in modes:
            start = time.perf_counter()
            rows += pooled(files, embedder)
            timing["pooled_seconds"] = time.perf_counter() - start
        timing["embedder_shortened_texts"] = float(embedder.shortened)
        version = server_version()
        cache.close()
    write_jsonl_gz(raw, rows)
    meta = {"questions_per_file": len(files[positions[0]]), "positions": positions, "modes": modes, "distinct_passages": len(every), "timing_seconds": timing,
            "llama_server": version, "python": platform.python_version(), **margin.provenance(), "depth": DEPTH, "seed": 20261217}
    (args.out / "run.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    (args.out / "tables.md").write_text(tables(rows), encoding="utf-8")
    (args.out / "SHA256SUMS").write_text(checksums(args.out), encoding="utf-8")
    print(tables(rows))


if __name__ == "__main__":
    main()
