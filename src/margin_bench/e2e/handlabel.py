"""`python -m margin_bench.e2e.handlabel export --work W --questions Q --out D [--n 40 | --all]`: the files the owner reads to label answers by hand.

Rows are every judged answer of the work folder (a verdict with a usable reply; error verdicts have no label to compare). Each row is the question, its type, the gold
answer and the model's answer. The judge's verdict is written ONLY to `sample-key.json` (open it after labelling); `sample-blind.jsonl` and `sample-sheet.md` carry no arm and no
label. The owner fills `labels-template.csv` (id,label) and saves it as `labels.csv`; `report --hand-labels D` reads it back and prints the agreement (judge/agreement.py).
The draw is seeded and balanced over (question type, arm cell); `--all` exports every answer instead of a sample.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from margin_bench.retrieval.longmemeval import load

from .analysis import outcomes
from .judge.handlabel import SAMPLE_SIZE, Judged, export_sample


def rows_from_work(work: Path, questions_path: Path, background: str = "off", repeat: int = 1) -> list[Judged]:
    questions = {q.id: q for q in load(questions_path)}
    official = outcomes.load(work, "official", background, repeat)
    strict = outcomes.load(work, "strict", background, repeat)
    rows: list[Judged] = []
    for (arm, mode, window), cell in sorted(official.cells.items()):
        for qid, found in sorted(cell.items()):
            question = questions.get(qid)
            if question is None:
                raise SystemExit(f"{qid}: not in the questions file {questions_path}")
            answer = found.result.get("answer")
            rows.append(Judged(qid, f"{arm}/m{mode}/{window}", found.qtype or question.type, question.text, question.answer, answer if isinstance(answer, str) else "",
                               found.correct, strict.get((arm, mode, window))[qid].correct))
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="margin_bench.e2e.handlabel", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export", help="write the sample files for hand labelling")
    e.add_argument("--work", type=Path, required=True)
    e.add_argument("--questions", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--n", type=int, default=SAMPLE_SIZE)
    e.add_argument("--all", action="store_true", help="export every judged answer instead of a sample")
    e.add_argument("--background-jobs", choices=("on", "off"), default="off")
    args = p.parse_args(argv)
    rows = rows_from_work(args.work, args.questions, args.background_jobs)
    if not rows:
        raise SystemExit(f"{args.work}: no judged answers to export (run judge_run first)")
    sample = export_sample(rows, args.out, len(rows) if args.all else args.n)
    print(f"wrote {len(sample)} answer(s) of {len(rows)} to {args.out}: sample-blind.jsonl, sample-sheet.md, labels-template.csv (fill, save as labels.csv), sample-key.json (do not open before labelling)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
