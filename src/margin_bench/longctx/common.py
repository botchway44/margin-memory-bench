"""What the two long-context benchmarks share: one ranking per arm, the gold rank, and a paired cluster bootstrap. Standard library only.

An arm returns the documents it RETURNS, best first. A document the arm does not return is a miss: unlike `margin_bench.retrieval.arms.complete`, nothing is padded in corpus
order, because that would hand the early documents a rank the product never gives them (Margin's search returns only what matches). The three arms:

    fts     Margin's FileIndex matches (AND of the words, else OR), best first
    dense   the bge-small ranking, cut to its first `DEPTH`
    hybrid  reciprocal rank fusion (k = 60, equal weights) of the first `DEPTH` of each, as in the 2026-12-17 comparison
"""

from __future__ import annotations

import gzip
import heapq
import json
import math
import random
from array import array
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from margin_bench.retrieval.arms import Fts5Arm
from margin_bench.retrieval.arms_dense import FUSE_DEPTH, DenseArm, Embedder, rrf
from margin_bench.retrieval.longmemeval import Question

DEPTH = FUSE_DEPTH  # 50: what each list contributes to the fusion; ranks beyond it are not kept
SEED = 20261217
RESAMPLES = 10_000
KS = (1, 3, 8)
ARMS = ("fts5", "dense", "hybrid")
ARM_LABEL = {"fts5": "FTS5 (Margin)", "dense": "dense (bge-small)", "hybrid": "hybrid (FTS5 + bge-small, RRF)"}


class DepthFts5Arm(Fts5Arm):
    """The same index and query as `Fts5Arm`, but only the first `depth` matches are fetched (a pool of 50 000 passages would otherwise build a snippet for every match)."""

    def __init__(self, depth: int = DEPTH) -> None:
        super().__init__("user")
        self.depth = depth

    def matches(self, question: Question) -> list[int]:
        return [int(str(h["key"])) for h in self._index.search(question.text, question.id, self.depth)]


class FastDenseArm(DenseArm):
    """`DenseArm` with the same vectors and the same cosine, scored with `math.sumprod` (about 10x faster than the zip loop); the result is cut to its first `depth`."""

    def __init__(self, embedder: Embedder, depth: int = DEPTH) -> None:
        super().__init__(embedder)
        self.depth = depth
        self._flat: list[array[float]] = []
        self._owner: list[int] = []

    def index(self, question: Question) -> None:
        super().index(question)
        self._flat = [v for group in self._vectors for v in group]
        self._owner = [i for i, group in enumerate(self._vectors) for _ in group]

    def top(self, text: str) -> list[int]:
        query = self.embedder.query(text)
        best: dict[int, float] = {}
        for owner, vector in zip(self._owner, self._flat):
            score = math.sumprod(query, vector)
            if score > best.get(owner, -math.inf):
                best[owner] = score
        return heapq.nsmallest(self.depth, best, key=lambda i: (-best[i], i))


def rank_arms(fts: Fts5Arm, dense: FastDenseArm, question: Question) -> dict[str, list[int]]:
    """The documents (positions) each arm returns for `question`, best first. Both arms must have indexed the same corpus."""
    lexical = fts.matches(question)
    semantic = dense.top(question.text)
    return {"fts5": lexical[:DEPTH], "dense": semantic, "hybrid": rrf([lexical, semantic])}


def gold_rank(returned: Sequence[int], gold: Iterable[int]) -> int:
    """1-based rank of the best-placed gold document among those returned; 0 when none was returned."""
    wanted = set(gold)
    for rank, position in enumerate(returned, start=1):
        if position in wanted:
            return rank
    return 0


def hit(rank: int, k: int) -> bool:
    return 0 < rank <= k


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


@dataclass(frozen=True)
class Paired:
    n: int
    a: float  # mean of the first arm
    b: float  # mean of the second arm
    diff: float  # b - a
    low: float  # 95% percentile bootstrap interval of the difference
    high: float
    wins: int  # units where b hit and a missed
    losses: int  # units where a hit and b missed


def paired(units: Sequence[tuple[str, float, float]], resamples: int = RESAMPLES, seed: int = SEED) -> Paired:
    """`units` are (cluster, score of arm a, score of arm b). The bootstrap resamples CLUSTERS (a question asked at five gold positions, or a needle placed at several depths,
    is one cluster, because its units are not independent) and keeps the units of each drawn cluster together."""
    clusters: dict[str, list[float]] = {}
    for cluster, a, b in units:
        entry = clusters.setdefault(cluster, [0.0, 0.0, 0.0])
        entry[0] += b - a
        entry[1] += 1.0
    sums = [e[0] for e in clusters.values()]
    counts = [e[1] for e in clusters.values()]
    m = len(sums)
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(resamples):
        picks = rng.choices(range(m), k=m)
        means.append(sum(sums[i] for i in picks) / sum(counts[i] for i in picks))
    means.sort()
    n = len(units)
    mean_a = sum(a for _, a, _ in units) / n
    mean_b = sum(b for _, _, b in units) / n
    return Paired(n, mean_a, mean_b, mean_b - mean_a, means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1],
                  sum(1 for _, a, b in units if b > a), sum(1 for _, a, b in units if a > b))


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def signed(x: float) -> str:
    return f"{100 * x:+.1f}"


PAIRED_HEAD = "| group | n | FTS5 % | dense % | hybrid % | hybrid - FTS5 (points, 95% interval) | wins / losses |\n|---|---|---|---|---|---|---|"


def table_row(label: str, rows: Sequence[dict[str, object]], k: int, cluster: Callable[[dict[str, object]], str]) -> str:
    """One table line for the rows (each holds `rank`: arm -> gold rank) at recall@k: the three recalls, and hybrid against FTS5 paired over the clusters."""

    def scores(arm: str) -> list[float]:
        return [1.0 if hit(rank_of(r, arm), k) else 0.0 for r in rows]

    fts, hyb = scores("fts5"), scores("hybrid")
    p = paired([(cluster(r), a, b) for r, a, b in zip(rows, fts, hyb)])
    return f"| {label} | {p.n} | {pct(p.a)} | {pct(mean(scores('dense')))} | {pct(p.b)} | {signed(p.diff)} [{signed(p.low)}, {signed(p.high)}] | {p.wins} / {p.losses} |"


def rank_of(row: dict[str, object], arm: str) -> int:
    ranks = row["rank"]
    if not isinstance(ranks, dict):
        raise TypeError("rank must be a table of arms")
    value = ranks[arm]
    if not isinstance(value, int):
        raise TypeError("a rank must be an integer")
    return value


def write_jsonl_gz(path: Path, rows: Iterable[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, separators=(",", ":")) + "\n")


def read_jsonl_gz(path: Path) -> list[dict[str, object]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def int_field(row: dict[str, object], key: str) -> int:
    value = row[key]
    if not isinstance(value, int):
        raise TypeError(f"{key} must be an integer")
    return value


def str_field(row: dict[str, object], key: str) -> str:
    value = row[key]
    if not isinstance(value, str):
        raise TypeError(f"{key} must be text")
    return value


def group_by(rows: Iterable[dict[str, object]], key: Callable[[dict[str, object]], object]) -> dict[object, list[dict[str, object]]]:
    out: dict[object, list[dict[str, object]]] = {}
    for row in rows:
        out.setdefault(key(row), []).append(row)
    return dict(sorted(out.items(), key=lambda kv: (0, kv[0], "") if isinstance(kv[0], (int, float)) else (1, 0, str(kv[0]))))
