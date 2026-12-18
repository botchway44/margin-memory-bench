"""Paired comparison of retrieval arms from the per-question score files that `evaluate.py --dump` writes (C-434). Not part of pytest.

    uv run python -m margin_bench.retrieval.paired ../docs/evals/retrieval-compare-2026-12-17/raw/level1-S.scores.jsonl.gz --base "R0 FTS5"
    ... turns.scores.jsonl --merge level1-S.scores.jsonl.gz --base "R0 FTS5" --only "[sessions]"      page arms (collapsed) against the session-level baseline

The difference of every other arm against the base arm, per question, at one k: the mean, a 95% percentile bootstrap interval (10,000 resamples, a fixed
seed, so two runs print the same numbers) and the number of questions the arm wins and loses. Also the per-type table of the base arm and the named arms.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
from collections import defaultdict
from pathlib import Path

SEED = 20261217
RESAMPLES = 10_000


def load(path: Path) -> dict[str, dict[str, dict[str, object]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    by_arm: dict[str, dict[str, dict[str, object]]] = defaultdict(dict)
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            by_arm[row["arm"]][row["id"]] = row
    return by_arm


def number(row: dict[str, object], metric: str, k: str) -> float:
    scores = row[metric]
    if not isinstance(scores, dict):
        raise TypeError(f"{metric} is not a table of k values")
    value = scores[k]
    if not isinstance(value, (int, float)):
        raise TypeError(f"{metric}@{k} is not a number")
    return float(value)


def bootstrap(diffs: list[float], rng: random.Random) -> tuple[float, float]:
    n = len(diffs)
    means = sorted(
        sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(RESAMPLES)
    )
    return means[int(0.025 * RESAMPLES)], means[int(0.975 * RESAMPLES)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument(
        "--base", default="R0 FTS5", help="the start of the base arm's name"
    )
    parser.add_argument("-k", default="8")
    parser.add_argument("--merge", type=Path, action="append", default=[], help="also read the arms of this score file (e.g. the session-level run to compare against)")
    parser.add_argument("--only", default=None, help="keep only the arms whose name contains this text (the base arm is always kept)")
    args = parser.parse_args()
    by_arm = load(args.scores)
    for extra in args.merge:
        by_arm.update(load(extra))
    if args.only is not None:
        base_name = next(a for a in by_arm if a.startswith(args.base))
        by_arm = defaultdict(dict, {a: rows for a, rows in by_arm.items() if a == base_name or args.only in a})
    base = next(a for a in by_arm if a.startswith(args.base))
    ids = sorted(by_arm[base])
    rng = random.Random(SEED)
    print(
        f"base: {base}; k={args.k}; {len(ids)} questions; mean difference [95% CI] and wins/losses"
    )
    for arm in by_arm:
        if arm == base:
            continue
        cells = []
        for metric in ("any", "all", "ndcg"):
            diffs = [
                number(by_arm[arm][i], metric, args.k)
                - number(by_arm[base][i], metric, args.k)
                for i in ids
            ]
            lo, hi = bootstrap(diffs, rng)
            wins = sum(1 for d in diffs if d > 1e-9)
            losses = sum(1 for d in diffs if d < -1e-9)
            cells.append(
                f"{metric} {100 * sum(diffs) / len(diffs):+5.1f} [{100 * lo:+5.1f},{100 * hi:+5.1f}] {wins}/{losses}"
            )
        print(f"{arm[:60]:62}" + " | ".join(cells))


if __name__ == "__main__":
    main()
