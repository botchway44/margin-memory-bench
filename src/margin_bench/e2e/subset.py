"""The question subsets of the end-to-end run, drawn by a fixed rule and committed as ids (docs/plans/longmemeval-adapter.md section 4).

Main subset: 6 questions per question type (6 types, 36 in all). For each type, in alphabetical order of the type name: take the type's question ids sorted
as text, and draw 6 with `random.Random(20261217).sample(ids, 6)` (a fresh generator per type, so one type's draw never depends on the others). Abstention questions
(id ends `_abs`) are not drawn separately: they sit inside their types and come out at their natural share. The ids are written sorted.

Secondary subset: the questions where hybrid and FTS5 disagreed on recall_all at k = 8 in the retrieval-only run (`level1-S.scores.jsonl.gz`: arms
"R0 FTS5 (user turns, ..." and "R2 hybrid (FTS5 + dense bge-small, RRF)"). It is labelled "selected, not representative".

    python -m margin_bench.e2e.subset --dataset ~/margin-bench-data/longmemeval/longmemeval_s_cleaned.json --out fixtures/subset-36.json
    python -m margin_bench.e2e.subset --scores <repo>/docs/evals/retrieval-compare-2026-12-17/raw/level1-S.scores.jsonl.gz --out-secondary fixtures/subset-hybrid-disagree.json
    add --check to compare the committed file with a fresh draw instead of writing (exit 1 on a difference)
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

from margin_bench.retrieval.longmemeval import stream

from .jsonx import as_dict, as_list, as_str, parse_object

SEED = 20261217
PER_TYPE = 6
BASE_ARM = "R0 FTS5 (user turns"
OTHER_ARM = "R2 hybrid (FTS5 + dense bge-small"
METRIC, K = "all", "8"


class SubsetError(ValueError):
    """The data cannot give the subset the rule asks for."""


def draw(pairs: Iterable[tuple[str, str]], per_type: int = PER_TYPE, seed: int = SEED) -> dict[str, list[str]]:
    """`pairs` are (question id, question type). Returns the drawn ids per type, each list sorted."""
    by_type: dict[str, list[str]] = defaultdict(list)
    for qid, qtype in pairs:
        by_type[qtype].append(qid)
    drawn: dict[str, list[str]] = {}
    for qtype in sorted(by_type):
        ids = sorted(by_type[qtype])
        if len(ids) < per_type:
            raise SubsetError(f"type {qtype} has {len(ids)} questions, fewer than {per_type}")
        drawn[qtype] = sorted(random.Random(seed).sample(ids, per_type))
    return drawn


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main_subset(dataset: Path, per_type: int = PER_TYPE, seed: int = SEED) -> dict[str, object]:
    pairs = [(q.id, q.type) for q in stream(dataset)]
    by_type = draw(pairs, per_type, seed)
    ids = sorted(i for group in by_type.values() for i in group)
    return {
        "rule": f"per question type (alphabetical): sorted ids, random.Random({seed}).sample(ids, {per_type}); abstention at its natural share; ids sorted",
        "seed": seed, "per_type": per_type, "dataset": dataset.name, "dataset_sha256": sha256_of(dataset), "questions_in_dataset": len(pairs),
        "by_type": by_type, "ids": ids, "abstention_ids": [i for i in ids if i.endswith("_abs")],
        "abstention_in_dataset": sum(1 for qid, _ in pairs if qid.endswith("_abs")),
    }


def _score(row: dict[str, object]) -> float:
    table = as_dict(row[METRIC], METRIC)
    value = table[K]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SubsetError(f"{METRIC}@{K} is not a number")
    return float(value)


def read_scores(path: Path) -> dict[str, dict[str, float]]:
    """arm name -> {question id: recall_all@8}."""
    opener = gzip.open if path.suffix == ".gz" else open
    arms: dict[str, dict[str, float]] = defaultdict(dict)
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = as_dict(json.loads(line), "score row")
            arms[as_str(row["arm"], "arm")][as_str(row["id"], "id")] = _score(row)
    return arms


def arm_named(arms: dict[str, dict[str, float]], start: str) -> str:
    found = [name for name in arms if name.startswith(start)]
    if len(found) != 1:
        raise SubsetError(f"expected one arm starting {start!r}, found {found}")
    return found[0]


def disagreement(arms: dict[str, dict[str, float]]) -> dict[str, object]:
    base, other = arm_named(arms, BASE_ARM), arm_named(arms, OTHER_ARM)
    if arms[base].keys() != arms[other].keys():
        raise SubsetError("the two arms were not scored on the same questions")
    wins = sorted(q for q in arms[base] if arms[other][q] > arms[base][q])
    losses = sorted(q for q in arms[base] if arms[other][q] < arms[base][q])
    return {
        "rule": f"questions where {other} and {base} differ on recall_{METRIC}@{K} (retrieval only); selected, not representative",
        "base_arm": base, "other_arm": other, "metric": f"recall_{METRIC}@{K}", "scored_questions": len(arms[base]),
        "hybrid_wins": wins, "hybrid_losses": losses, "ids": sorted(wins + losses),
    }


def secondary_subset(scores: Path) -> dict[str, object]:
    return {**disagreement(read_scores(scores)), "source": scores.name, "source_sha256": sha256_of(scores)}


def render(subset: dict[str, object]) -> str:
    return json.dumps(subset, indent=1, ensure_ascii=False) + "\n"


def check_ids(path: Path, fresh: dict[str, object]) -> bool:
    """True when the committed file lists the same ids (and per-type grouping, when it has one) as a fresh draw."""
    saved = parse_object(path.read_text(encoding="utf-8"), str(path))
    same = [as_str(i, "id") for i in as_list(saved.get("ids"), "ids")] == fresh["ids"]
    return same and saved.get("by_type", fresh.get("by_type")) == fresh.get("by_type")


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="margin_bench.e2e.subset", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--out", type=Path, help="where the main subset goes")
    p.add_argument("--scores", type=Path)
    p.add_argument("--out-secondary", type=Path)
    p.add_argument("--check", action="store_true", help="compare the committed file(s) with a fresh draw; write nothing")
    args = p.parse_args(argv)
    jobs: list[tuple[Path, dict[str, object]]] = []
    if args.dataset and args.out:
        jobs.append((args.out, main_subset(args.dataset)))
    if args.scores and args.out_secondary:
        jobs.append((args.out_secondary, secondary_subset(args.scores)))
    if not jobs:
        raise SystemExit("give --dataset with --out, and/or --scores with --out-secondary")
    bad = 0
    for path, fresh in jobs:
        if args.check:
            ok = check_ids(path, fresh)
            print(f"{path}: {'matches a fresh draw' if ok else 'DIFFERS from a fresh draw'}")
            bad += 0 if ok else 1
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(render(fresh), encoding="utf-8")
            print(f"wrote {path}: {len(as_list(fresh['ids'], 'ids'))} ids")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
