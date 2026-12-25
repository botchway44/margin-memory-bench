"""`python -m margin_bench.e2e.score`: score every result file of a work folder WITHOUT a judge, with a metric a lane registered (lanes.py).

    python -m margin_bench.e2e.score --metric <name> --work <work folder> --questions <converted questions.json> [--side <side.json>]

The runner owns the loop and the files; the lane owns the metric. For each `<work>/results/**/*.json` that has no verdict yet, the metric's scorer is called with the question and the result
and the verdict it returns is written to `<work>/judged/<same path>` in the shape analysis/outcomes.py reads (`path`, `official`, `strict`, `flags`, ...). Nothing here starts a server.
The right answers stay outside the work folder: `--questions` and `--side` inside `--work` are refused (the chat model can read the work folder).
A result whose `finish_reason` is `length` gets the flag `finish_reason length` (the answer limit was reached, often inside the thinking: the answer may be missing, not wrong).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from margin_bench.retrieval.longmemeval import Question, load

from . import lanes
from .jsonx import as_dict, get_str
from .lanes import Scorer
from .results import atomic_write


def score_work(work: Path, questions: Mapping[str, Question], scorer: Scorer) -> tuple[int, Counter[str]]:
    """Write a verdict for every result file that has none; returns (how many written, the count of each flag over them)."""
    base = work / "results"
    written = 0
    flagged: Counter[str] = Counter()
    for path in sorted(p for p in base.rglob("*.json") if not p.name.startswith(".")) if base.is_dir() else []:
        rel = path.relative_to(base)
        target = work / "judged" / rel
        if target.is_file():
            continue
        result = as_dict(json.loads(path.read_text(encoding="utf-8")), str(path))
        qid = get_str(result, "qid")
        question = questions.get(qid)
        if question is None:
            raise SystemExit(f"{path}: question {qid!r} is not in the questions file")
        out = scorer(question, result)
        raised = out.get("flags")
        flags = [str(f) for f in raised] if isinstance(raised, list) else []
        if get_str(result, "finish_reason") == "length":
            flags.append("finish_reason length")
        if flags or "flags" in out:
            out["flags"] = flags
        atomic_write(target, json.dumps(out, indent=1, ensure_ascii=False) + "\n")
        written += 1
        for flag in flags:
            flagged[str(flag)] += 1
    return written, flagged


def main(argv: Sequence[str] | None = None) -> int:
    lanes.load_installed()
    p = argparse.ArgumentParser(prog="margin_bench.e2e.score", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    names = lanes.metric_names()
    if not names:
        raise SystemExit("no lane with a metric is installed: install the package of the benchmark you want to score (see the README, 'Other benchmarks on this runner')")
    p.add_argument("--metric", required=True, choices=names, help="a metric of an installed lane: " + ", ".join(names))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--questions", type=Path, required=True, help="the converted questions.json; it must not be inside --work, which the model's runs write to")
    p.add_argument("--side", type=Path, help="the converter's side.json (default: side.json beside --questions)")
    args = p.parse_args(argv)
    if not args.questions.is_file():
        raise SystemExit(f"{args.questions}: the questions file is needed")
    work = args.work.resolve()
    if args.questions.resolve().is_relative_to(work):
        raise SystemExit(f"--questions {args.questions} is inside --work: keep the right answers outside the work folder")
    side = args.side or args.questions.parent / "side.json"
    if side.resolve().is_relative_to(work):
        raise SystemExit(f"--side {side} is inside --work: keep the right answers outside the work folder")
    questions = {q.id: q for q in load(args.questions)}
    scorer = lanes.metric(args.metric)(questions, side if side.is_file() else None)
    written, flagged = score_work(args.work, questions, scorer)
    print(f"{written} verdict(s) written; flagged for a hand check: " + (", ".join(f"{k} {v}" for k, v in sorted(flagged.items())) or "none"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
