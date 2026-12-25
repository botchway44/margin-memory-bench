"""`python -m margin_bench.e2e.judge_run`: judge every result file of a work folder that has no verdict yet (docs/plans/longmemeval-adapter.md section 5).

    python -m margin_bench.e2e.judge_run --work <work folder> --judge-url <chat server URL> [--questions <longmemeval json>] --judge-model <gguf> [--retry-errors]

Walks `<work>/results/**/*.json` in sorted order. For each file with no `<work>/judged/<same relative path>`, the model
judge (judge/judge.py: the official prompt, one user message, temperature 0, 10 tokens, the fixed seed, thinking off) asks the server at `--judge-url`; it ALWAYS gives the
label, and the deterministic pre-check is stored beside it (`precheck`) as a cross-check. An unusable reply (HTTP error, empty, no yes or no) is a written verdict with
`path: "error"`: the analysis leaves it out and counts it, the batch goes on, and a resume does not ask it again unless `--retry-errors` is given. The verdict
(`Verdict.as_json()`, the shape analysis/outcomes.py reads) is written atomically, so a killed run leaves whole files only and the next run skips them: a restart
costs nothing already done.

The judge server is NOT the answerer's: the operator starts it (a fresh llama-server process with the same Qwen4 GGUF, `-c 8192 -np 1`), and this module never starts or
touches the servers of `run.py`. A prompt carries the question, the gold answer and the response only (judge/prompts.py): no tools, no chat history, no Margin context.
A URL on a live port (8123, 8124, 6026, 8888), on any host, is refused with exit code 4 before anything is read. The gold answers and question texts come from
`--questions` (default `<work>/questions.json`); the result files hold the answer only. At the end it prints how many verdicts were written and, over all verdicts in
`judged/`, the counts per decision path and per question type.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import urlsplit

from margin_bench.retrieval.longmemeval import Question, load

from . import provenance
from .jsonx import ShapeError, as_dict, get_str
from .judge.client import ChatJudge, JudgeError
from .judge.judge import JudgeInput, judge_answer
from .procs import LIVE_PORTS, LivePortRefused, refuse_live_port
from .results import atomic_write
from .servers import default_hash_cache

LIVE_EXIT = 4


def refuse_live_url(url: str) -> None:
    """Refuse a URL whose port is one of the owner's live ports, whatever the host (a tunnel to 8123 looks like any other host)."""
    try:
        port = urlsplit(url if "//" in url else f"//{url}").port
    except ValueError as error:
        raise SystemExit(f"--judge-url {url!r} is not a URL: {error}") from error
    if port in LIVE_PORTS:
        refuse_live_port(port, f"--judge-url {url}")


def result_files(work: Path) -> list[Path]:
    return sorted(p for p in (work / "results").rglob("*.json") if not p.name.startswith("."))


def pending(work: Path) -> list[Path]:
    """The result files with no verdict yet, as paths relative to `<work>/results`."""
    base = work / "results"
    return [p.relative_to(base) for p in result_files(work) if not (work / "judged" / p.relative_to(base)).is_file()]


def clear_errors(work: Path) -> int:
    """Delete the error verdicts so the next pass asks again; returns how many."""
    cleared = 0
    for path in sorted((work / "judged").rglob("*.json")) if (work / "judged").is_dir() else []:
        if get_str(as_dict(json.loads(path.read_text(encoding="utf-8")), str(path)), "path") == "error":
            path.unlink()
            cleared += 1
    return cleared


def judged_text(result: dict[str, object]) -> str:
    """The response the judge sees. A run that ended early (turn_limit, loop, stalled) without a real final answer has no answer: the judge gets an EMPTY response (the precheck then says no; the label still comes from the judge model, which almost always says wrong for an empty answer: a yes is flagged for hand review)
    and the printed text stays in the result file. Without this a preamble such as "I don't have information yet, let me search" scored as a correct abstention. Older result files have
    neither field, so their grades do not change."""
    if result.get("ended_early") is True and result.get("answer_final") is not True:
        return ""
    return get_str(result, "answer")


def judge_input(result: dict[str, object], questions: dict[str, Question], where: Path) -> JudgeInput:
    qid = get_str(result, "qid")
    question = questions.get(qid)
    if question is None:
        raise SystemExit(f"{where}: question {qid!r} is not in the questions file; the gold answer is needed to judge it")
    return JudgeInput(qid, get_str(result, "qtype") or question.type, question.text, question.answer, judged_text(result))


def judge_pending(work: Path, judge: ChatJudge, questions: dict[str, Question], model_sha256: dict[str, str] | None = None) -> int:
    """Judge and write every pending result; returns how many verdicts were written."""
    written = 0
    for rel in pending(work):
        source = work / "results" / rel
        result = as_dict(json.loads(source.read_text(encoding="utf-8")), str(source))
        verdict = judge_answer(judge, judge_input(result, questions, source), model_sha256)
        atomic_write(work / "judged" / rel, json.dumps(verdict.as_json(), indent=1, ensure_ascii=False) + "\n")
        written += 1
    return written


def counts(work: Path) -> tuple[Counter[str], Counter[tuple[str, str]]]:
    """Over every verdict in `judged/`: per decision path, and per (question type, path)."""
    by_path: Counter[str] = Counter()
    by_type: Counter[tuple[str, str]] = Counter()
    for path in sorted((work / "judged").rglob("*.json")):
        verdict = as_dict(json.loads(path.read_text(encoding="utf-8")), str(path))
        by_path[get_str(verdict, "path")] += 1
        by_type[(get_str(verdict, "question_type"), get_str(verdict, "path"))] += 1
    return by_path, by_type


def render(written: int, left: int, by_path: Counter[str], by_type: Counter[tuple[str, str]]) -> str:
    lines = [f"{written} verdict(s) written, {left} result file(s) still without one", "decided by: " + (", ".join(f"{k} {v}" for k, v in sorted(by_path.items())) or "nothing yet")]
    for qtype in sorted({t for t, _ in by_type}):
        lines.append(f"  {qtype}: " + ", ".join(f"{p} {by_type[(qtype, p)]}" for p in sorted({p for t, p in by_type if t == qtype})))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="margin_bench.e2e.judge_run", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--judge-url", required=True, help="the judge's own chat server (not the answerer's)")
    p.add_argument("--questions", type=Path, help="the LongMemEval json with the gold answers (default: <work>/questions.json)")
    p.add_argument("--judge-model", type=Path, required=True, help="the judge model's gguf (first shard): its sha256 goes into every verdict")
    p.add_argument("--retry-errors", action="store_true", help="ask again the answers whose earlier verdict was an error (an unusable judge reply)")
    args = p.parse_args(argv)
    try:
        refuse_live_url(args.judge_url)
    except LivePortRefused as error:
        print(f"refused: {error}")
        return LIVE_EXIT
    path = args.questions or args.work / "questions.json"
    if not path.is_file():
        raise SystemExit(f"{path}: the questions file (gold answers) is needed; pass --questions")
    questions = {q.id: q for q in load(path)}
    if args.retry_errors:
        print(f"{clear_errors(args.work)} error verdict(s) cleared", flush=True)
    try:
        written = judge_pending(args.work, ChatJudge(args.judge_url), questions, provenance.model_shas(args.judge_model, default_hash_cache()))
    except (JudgeError, ShapeError) as error:
        print(f"stopped: {error}; the verdicts written so far stay, run it again to resume")
        return 1
    by_path, by_type = counts(args.work)
    print(render(written, len(pending(args.work)), by_path, by_type))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
