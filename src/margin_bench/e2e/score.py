"""`python -m margin_bench.e2e.score`: score every result file of a work folder WITHOUT a judge (Lost in the Middle, counterfactual variant).

    python -m margin_bench.e2e.score --work <work folder> [--questions <converted questions.json>]

The right answer of a question is its `answer` field in the converted file (the REPLACEMENT value, see longctx/convert_litm.py). The metric is `best_subspan_em` of the Lost in the Middle
repository (Liu et al. 2023, MIT, `src/lost_in_the_middle/metrics.py`): normalise as the SQuAD script does (lower case, no punctuation, no articles a/an/the, single spaces) and call the
response correct when the normalised right answer occurs in the normalised response. Ported here, not fetched; `<think>` blocks are cut out first.

For each `<work>/results/**/*.json` without a verdict it writes `<work>/judged/<same path>` in the shape analysis/outcomes.py reads (`path: "metric"`, `official` = `strict` = correct) and
adds `flags` for the answers a person should read: more than 40 words, or a refusal ("I don't know", "not mentioned", ...). It never starts a server.
"""

from __future__ import annotations

import argparse
import json
import re
import string
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from margin_bench.retrieval.longmemeval import Question, load

from .jsonx import as_dict, get_str
from .results import atomic_write

LONG_ANSWER_WORDS = 40
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_OPEN_THINK = re.compile(r"<think>.*\Z", re.DOTALL | re.IGNORECASE)  # a block that was never closed (the answer was cut off inside the thinking)
_PUNCT = frozenset(string.punctuation)
_ARTICLES = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_REFUSAL = re.compile(
    r"(i (do not|don't|dont) know|i'm not sure|i am not sure|i cannot|i can't|i couldn't|i could not|not mentioned|no (information|record|mention)|unable to (find|determine|answer)"
    r"|doesn't (say|mention|specify)|does not (say|mention|specify)|not (specified|provided|stated|available)|there is no|i have no)",
    re.IGNORECASE,
)


def strip_think(text: str) -> str:
    return _OPEN_THINK.sub("", _THINK.sub("", text)).strip()


def normalise(text: str) -> str:
    """The SQuAD / Lost in the Middle normalisation: lower case, punctuation removed, articles removed, whitespace collapsed."""
    lowered = text.lower()
    no_punct = "".join(ch for ch in lowered if ch not in _PUNCT)
    return " ".join(_ARTICLES.sub(" ", no_punct).split())


def best_subspan_em(response: str, right: str) -> bool:
    """True when the normalised right answer occurs in the normalised response (a substring, as in the paper's `best_subspan_em`)."""
    gold = normalise(right)
    return bool(gold) and gold in normalise(strip_think(response))


def flags_of(response: str) -> list[str]:
    text = strip_think(response)
    out: list[str] = []
    if len(text.split()) > LONG_ANSWER_WORDS:
        out.append(f"over {LONG_ANSWER_WORDS} words")
    if _REFUSAL.search(text):
        out.append("refusal")
    if not text:
        out.append("empty after cutting the thinking")
    return out


def verdict(question: Question, response: str) -> dict[str, object]:
    correct = best_subspan_em(response, question.answer)
    return {"question_id": question.id, "question_type": question.type, "abstention": False, "path": "metric", "metric": "best_subspan_em", "precheck": "undecided", "precheck_reason": "",
            "reply": "", "official": correct, "strict": correct, "error": "", "flags": flags_of(response), "right_answer": question.answer}


def score_work(work: Path, questions: dict[str, Question]) -> tuple[int, Counter[str]]:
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
        if qid not in questions:
            raise SystemExit(f"{path}: question {qid!r} is not in the questions file")
        out = verdict(questions[qid], get_str(result, "answer"))
        atomic_write(target, json.dumps(out, indent=1, ensure_ascii=False) + "\n")
        written += 1
        for flag in out["flags"] if isinstance(out["flags"], list) else []:
            flagged[str(flag)] += 1
    return written, flagged


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="margin_bench.e2e.score", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--questions", type=Path, help="the converted questions.json (default: <work>/questions.json)")
    args = p.parse_args(argv)
    path = args.questions or args.work / "questions.json"
    if not path.is_file():
        raise SystemExit(f"{path}: the questions file (right answers) is needed; pass --questions")
    written, flagged = score_work(args.work, {q.id: q for q in load(path)})
    print(f"{written} verdict(s) written; flagged for a hand check: " + (", ".join(f"{k} {v}" for k, v in sorted(flagged.items())) or "none"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
