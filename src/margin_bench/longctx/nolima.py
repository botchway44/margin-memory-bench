"""NoLiMa (Modarressi et al. 2025, Adobe Research Licence: noncommercial research), retrieval only: can the search return the chunk that holds the needle?

The needle shares almost no word with the question ("Actually, Yuki lives next to the Semper Opera House." against "Which character has been to Dresden?"). We cut a book into
chunks of 900 characters, plant the needle in the chunk that covers a depth, and ask the question. A document is one chunk; the gold document is the chunk holding the needle.
Design and the choices that differ from the NoLiMa harness: docs/plans/long-context-retrieval.md.

The data and everything derived from it (chunks, needles, per-placement scores) stay in the data folder; only code and aggregate tables are committed.

    uv run python -m margin_bench.longctx.nolima --out docs/results/nolima-retrieval-2026-12-23     (needs MARGIN_REPO and llama-server)
    uv run python -m margin_bench.longctx.nolima --report --out docs/results/nolima-retrieval-2026-12-23     rebuilds the tables from the saved scores
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from dataclasses import dataclass, replace
from pathlib import Path

from margin_bench import margin
from margin_bench.longctx.common import (
    ARMS,
    DEPTH,
    KS,
    PAIRED_HEAD,
    DepthFts5Arm,
    FastDenseArm,
    gold_rank,
    group_by,
    int_field,
    rank_arms,
    read_jsonl_gz,
    str_field,
    table_row,
    write_jsonl_gz,
)
from margin_bench.longctx.litm import as_question, checksums, server_version
from margin_bench.retrieval import data_dir
from margin_bench.retrieval.arms_dense import Embedder, cut
from margin_bench.retrieval.cache import VectorCache
from margin_bench.retrieval.llama import LlamaServer
from margin_bench.retrieval.models import MODELS

CHUNK_CHARS = 900
CHARS_PER_TOKEN = 4  # an approximation: the real tokenizer is not run
LENGTHS = (1000, 2000, 4000, 8000, 16000, 32000)  # tokens
DEPTHS = tuple(i / 10 for i in range(11))
BOOKS = 5


@dataclass(frozen=True)
class Pair:
    id: str  # template id, test name and question key: one needle-question pair
    template: str
    reasoning: str  # the NoLiMa reasoning type of the template
    hop: str  # the question key: onehop, twohop, twohop2
    needle: str
    question: str
    book: int
    index: int


def fill(text: str, args: list[str], char: str) -> str:
    out = text.replace("{CHAR}", char)
    for i, value in enumerate(args, start=1):
        out = out.replace("{" + str(i) + "}", value)
    return out


def load_pairs(path: Path) -> list[Pair]:
    """Every (template, test, question) of needle_set.json in file order (58 pairs for the standard set). The character and the book of a pair follow from its index."""
    pairs: list[Pair] = []
    for template in json.loads(path.read_text(encoding="utf-8")):
        characters = template["character_set"]
        for test, body in template["tests"].items():
            args = [str(a) for a in body["input_args"]]
            for hop, question in template["questions"].items():
                n = len(pairs)
                char = characters[n % len(characters)]
                pairs.append(Pair(f"{template['id']}/{test}/{hop}", str(template["id"]), str(template["reasoning_type"]), hop,
                                  fill(str(template["needle"]), args, char), fill(str(question), args, char), n % BOOKS, n))
    return pairs


def haystack(book: str, tokens: int) -> str:
    """The first tokens x 4 characters of the book, whitespace normalised and cut at a word."""
    return " ".join(book[: tokens * CHARS_PER_TOKEN + 40].split())[: tokens * CHARS_PER_TOKEN].rsplit(" ", 1)[0]


def chunks(text: str) -> list[str]:
    return cut(text, CHUNK_CHARS)


def plant(pieces: list[str], needle: str, depth: float) -> tuple[list[str], int]:
    """The chunks with the needle inserted, at a word boundary, in the chunk that covers `depth` (0 = start of the text, 1 = end). Returns them and the gold chunk's index."""
    total = sum(len(p) + 1 for p in pieces)
    target = min(int(depth * total), total - 1)
    start = 0
    for i, piece in enumerate(pieces):
        end = start + len(piece) + 1
        if target < end:
            at = target - start
            space = piece.find(" ", at)
            cut_at = len(piece) if space == -1 else space
            planted = (piece[:cut_at] + " " + needle + (" " + piece[cut_at:].lstrip() if piece[cut_at:].strip() else "")).strip()
            return pieces[:i] + [planted] + pieces[i + 1 :], i
        start = end
    raise AssertionError("depth outside the text")


def placement_rows(pair: Pair, books: list[str], fts: DepthFts5Arm, dense: FastDenseArm) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for tokens in LENGTHS:
        base = chunks(haystack(books[pair.book], tokens))
        for depth in DEPTHS:
            planted, gold = plant(base, pair.needle, depth)
            q = as_question(pair.id, pair.question, planted)
            fts.index(q)
            dense.index(q)
            ranked = rank_arms(fts, dense, q)
            rows.append({"pair": pair.id, "template": pair.template, "reasoning": pair.reasoning, "hop": pair.hop, "len": tokens, "depth": depth,
                         "chunks": len(planted), "rank": {arm: gold_rank(ranked[arm], [gold]) for arm in ARMS}})
    return rows


# ---------------------------------------------------------------- tables


def cluster_pair(row: dict[str, object]) -> str:
    return str_field(row, "pair")


def tables(rows: list[dict[str, object]]) -> str:
    out = ["## Primary comparison (fixed before the run): recall@8, hybrid against FTS5, all lengths and depths together", "", PAIRED_HEAD,
           table_row("all placements", rows, 8, cluster_pair), ""]
    out += ["Secondary tables follow. The pair (template, test, question) is the bootstrap cluster; a unit is one pair placed at one length and depth.", ""]
    for k in KS:
        out += [f"## recall@{k} by context length (tokens, approximate)", "", PAIRED_HEAD]
        out += [table_row(f"{length}", g, k, cluster_pair) for length, g in group_by(rows, lambda r: r["len"]).items() if isinstance(length, int)]
        out.append("")
    for k in KS:
        out += [f"## recall@{k} by depth (percent of the context)", "", PAIRED_HEAD]
        out += [table_row(f"{round(100 * float(str(depth)))}", g, k, cluster_pair) for depth, g in group_by(rows, lambda r: r["depth"]).items()]
        out.append("")
    out += ["## recall@8 by question type", "", PAIRED_HEAD]
    out += [table_row(str(hop), g, 8, cluster_pair) for hop, g in group_by(rows, lambda r: r["hop"]).items()]
    out += ["", "## recall@8 by reasoning type of the template", "", PAIRED_HEAD]
    out += [table_row(str(kind), g, 8, cluster_pair) for kind, g in group_by(rows, lambda r: r["reasoning"]).items()]
    longer = [r for r in rows if int_field(r, "len") >= 4000]
    out += ["", "## recall@8 at 4K tokens and longer (the shorter contexts hold fewer than 8 chunks, so k = 8 covers them whole)", "", PAIRED_HEAD, table_row("4K to 32K", longer, 8, cluster_pair), ""]
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="where the aggregate tables go (committed); the per-placement scores go to the data folder")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="the first N pairs (smoke run)")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--margin-repo", type=Path, default=None)
    args = parser.parse_args()
    raw = data_dir() / "results-nolima" / "nolima.scores.jsonl.gz"
    if args.report:
        rows = read_jsonl_gz(raw)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "tables.md").write_text(tables(rows), encoding="utf-8")
        (args.out / "SHA256SUMS").write_text(checksums(args.out), encoding="utf-8")
        return
    if args.margin_repo is not None:
        os.environ[margin.REPO_ENV] = str(args.margin_repo)
    root = data_dir() / "nolima"
    pairs = load_pairs(root / "needlesets" / "needle_set.json")[: args.limit]
    books = [(root / "haystack" / "rand_shuffle" / f"rand_book_{i}.txt").read_text(encoding="utf-8") for i in range(1, BOOKS + 1)]
    rows: list[dict[str, object]] = []
    start = time.perf_counter()
    with LlamaServer(MODELS["bge-small"], threads=args.threads) as server:
        cache = VectorCache(data_dir() / "cache" / "nolima-bge-small.sqlite")
        spec = MODELS["bge-small"]
        embedder = Embedder(server.client, replace(spec, chunk_chars=CHUNK_CHARS + 400), cache)  # room for the needle inside a chunk
        fts, dense = DepthFts5Arm(), FastDenseArm(embedder)
        for pair in pairs:
            rows += placement_rows(pair, books, fts, dense)
            print(f"pair {pair.index + 1}/{len(pairs)} {time.perf_counter() - start:.0f}s", flush=True)
        shortened = embedder.shortened
        version = server_version()
        cache.close()
    seconds = time.perf_counter() - start
    write_jsonl_gz(raw, rows)
    args.out.mkdir(parents=True, exist_ok=True)
    meta = {"pairs": len(pairs), "placements": len(rows), "lengths_tokens": LENGTHS, "depths": DEPTHS, "chunk_chars": CHUNK_CHARS, "chars_per_token": CHARS_PER_TOKEN,
            "seconds": seconds, "embedder_shortened_texts": shortened, "llama_server": version, "python": platform.python_version(), **margin.provenance(), "depth": DEPTH, "seed": 20261217}
    (args.out / "run.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    (args.out / "tables.md").write_text(tables(rows), encoding="utf-8")
    (args.out / "SHA256SUMS").write_text(checksums(args.out), encoding="utf-8")
    print(tables(rows))


if __name__ == "__main__":
    main()
