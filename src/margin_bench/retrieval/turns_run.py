"""Run the page-level arms of `turns.py` over LongMemEval and write per-question scores (not part of pytest).

    MARGIN_REPO=<margin checkout> uv run python -m margin_bench.retrieval.turns_run --split s --dump out.jsonl
    uv run python -m margin_bench.retrieval.turns_run --split s --per-type 2 --arms p-fts-both,p-dense-user      a smoke run

Every arm is scored twice from one ranking: over pages (gold = the pages with the evidence flag) and, collapsed, over sessions (gold = the paper's gold
sessions). The score file has one line per (arm, question) with the arm named "<arm> [pages]" or "<arm> [sessions]", so `paired.py` reads it as it is.
The same 419 questions the session-level run scores are scored here (`Question.paper_scored`).
"""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Protocol

from margin_bench import margin
from margin_bench.retrieval import data_dir
from margin_bench.retrieval.arms import TOP
from margin_bench.retrieval.evaluate import KS, Arms, Row, dump, pick, table
from margin_bench.retrieval.longmemeval import Question, stream
from margin_bench.retrieval.scoring import mean, ndcg_any, recall_all, recall_any, reciprocal_rank
from margin_bench.retrieval.turns import PageDenseArm, PageFts5Arm, PageHybridArm, assistant_gold_sessions, assistant_scored, collapse, page_gold, pages_of
from margin_bench.retrieval.turns_prefilter import PagePrefilterDenseArm, margin_prefilter, split_prefilter

ARM_NAMES = ("p-fts-both", "p-fts-user", "p-dense-user", "p-dense-both", "p-hyb50-user", "p-hyb8-user", "p-hyb50-both", "p-hyb8-both")
PREFILTER_ARMS = ("p-dense-user-pf", "p-dense-both-pf", "p-hyb8-user-pf", "p-hyb8-both-pf")  # the same, with the product's sign-code prefilter forced on (turns_prefilter.py)


class PageArm(Protocol):
    name: str

    def index(self, question: Question) -> None: ...

    def positions(self, question: Question) -> list[int]: ...


def dense_arm(factory: Arms, text: str, forced: bool, keep: int | None = None) -> PageDenseArm:
    """Dense over the user part or user and assistant; `forced`: Margin's sign-code prefilter (its own keep) used whatever the number of pieces."""
    if not forced:
        return PageDenseArm(factory.embedder("bge-small"), "user" if text == "user" else "both")
    own_keep, _ = margin_prefilter()
    return PagePrefilterDenseArm(factory.embedder("bge-small"), "user" if text == "user" else "both", keep=keep or own_keep, threshold=0)


def build(factory: Arms, name: str) -> PageArm:
    """An arm by name. "hyb<depth>-<text>": the shipped FTS5 over both columns fused with dense over the page's user part (or user and assistant). A "-pf" ending: the dense side uses the prefilter (Margin's own keep); "-pf500": keep 500 instead."""
    name, forced, keep = split_prefilter(name)
    if name == "p-fts-both":
        return PageFts5Arm("both")
    if name == "p-fts-user":
        return PageFts5Arm("user")
    if name in ("p-dense-user", "p-dense-both"):
        return dense_arm(factory, "user" if name.endswith("user") else "both", forced, keep)
    if name.startswith("p-hyb"):
        depth, text = name[len("p-hyb") :].split("-")
        if text not in ("user", "both"):
            raise SystemExit(f"unknown arm {name!r}")
        return PageHybridArm(PageFts5Arm("both"), dense_arm(factory, text, forced, keep), depth=int(depth))
    raise SystemExit(f"unknown arm {name!r}; choose from: {', '.join((*ARM_NAMES, *PREFILTER_ARMS))}")


def score(ranked: list[str], gold: frozenset[str], seconds: float, qid: str, kind: str) -> Row:
    ks = (*KS, TOP)
    return Row(
        qid, kind, {k: recall_any(ranked, gold, k) for k in ks}, {k: recall_all(ranked, gold, k) for k in ks}, {k: ndcg_any(ranked, gold, k) for k in ks}, reciprocal_rank(ranked, gold, 10), seconds
    )


def run(arms: Sequence[PageArm], questions: Iterable[Question], assistant_scope: bool = False) -> dict[str, list[Row]]:
    rows: dict[str, list[Row]] = {}
    for arm in arms:
        rows[f"{arm.name} [pages]"] = []
        rows[f"{arm.name} [sessions]"] = []
    for n, q in enumerate(questions, start=1):
        if not (assistant_scored(q) if assistant_scope else q.paper_scored()):
            continue
        pages = pages_of(q)
        gold_pages = page_gold(q, pages, assistant_scope)
        gold_sessions = assistant_gold_sessions(q) if assistant_scope else q.paper_gold()
        for arm in arms:
            arm.index(q)
            start = time.perf_counter()
            order = arm.positions(q)
            seconds = time.perf_counter() - start
            rows[f"{arm.name} [pages]"].append(score([pages[i].id for i in order], gold_pages, seconds, q.id, q.type))
            rows[f"{arm.name} [sessions]"].append(score(collapse(q, pages, order), gold_sessions, seconds, q.id, q.type))
        if n % 25 == 0:
            print(f"  {n} questions", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("s", "m"), default="s")
    parser.add_argument("--file", type=Path, default=None)
    parser.add_argument("--per-type", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--arms", default=",".join(ARM_NAMES), help="comma list from: " + ", ".join((*ARM_NAMES, *PREFILTER_ARMS)))
    parser.add_argument("--assistant-scope", action="store_true", help="score the questions the paper leaves out because their evidence is only in an assistant reply")
    parser.add_argument("--dump", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--margin-repo", type=Path, default=None)
    args = parser.parse_args()
    if args.margin_repo is not None:
        os.environ[margin.REPO_ENV] = str(args.margin_repo)
    path = args.file or data_dir() / "longmemeval" / f"longmemeval_{args.split}_cleaned.json"
    factory = Arms(args.threads)
    try:
        arms = [build(factory, name) for name in args.arms.split(",")]
        print("\n".join(f"{key}: {value}" for key, value in margin.provenance().items()))
        rows = run(arms, pick(stream(path), args.per_type, args.limit), args.assistant_scope)
        if args.dump is not None:
            dump(args.dump, rows)
        for name, group in rows.items():
            print(f"\n== {name}\n" + "\n".join(table(group)))
            print("by k: " + "  ".join(f"k={k}: {float(mean([r.any_[k] for r in group])):.3f}/{float(mean([r.all_[k] for r in group])):.3f}" for k in sorted((*KS, TOP))))
    finally:
        factory.close()


if __name__ == "__main__":
    main()
