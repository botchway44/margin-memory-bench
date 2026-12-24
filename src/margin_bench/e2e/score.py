"""`python -m margin_bench.e2e.score`: score every result file of a work folder WITHOUT a judge (Lost in the Middle, both variants).

    python -m margin_bench.e2e.score --work <work folder> --questions <converted questions.json> [--side <side.json>]

The right answer of a question is its `answer` field in the converted file (the REPLACEMENT value, see longctx/convert_litm.py). The metric is `best_subspan_em` of the Lost in the Middle
repository (Liu et al. 2023, MIT, `src/lost_in_the_middle/metrics.py`): normalise as the SQuAD script does (lower case, no punctuation, no articles a/an/the, single spaces) and call the
response correct when the normalised right answer occurs in the normalised response. Ported here (the original variant's port is tested against the paper's own file at its pinned commit, longctx/litm_original.py); `<think>` blocks are cut out first.

For the original variant (alias lists in `side.json`) the right answer is any accepted answer and only the FIRST LINE of the response is scored, as the paper's evaluate_qa_responses.py does (`any_line` records
the whole-response result as a diagnostic). A result whose `finish_reason` is `length` is flagged.

For each `<work>/results/**/*.json` without a verdict it writes `<work>/judged/<same path>` in the shape analysis/outcomes.py reads (`path: "metric"`; `official` = best_subspan_em, `strict` = the same with whole words only) and
adds `flags` (also `said_original`: the response holds the ORIGINAL answer, i.e. it came from memory of the real world) for the answers a person should read: more than 40 words, or a refusal ("I don't know", "not mentioned", ...). It never starts a server.
"""

from __future__ import annotations

import argparse
import json
import re
import string
import sys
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
_POSSESSIVE = re.compile(r"['\u2019]s\b")
_ARTICLES = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_REFUSAL = re.compile(
    r"(i (do not|don't|dont) know|no idea|unknown|cannot be determined|can't be determined|can not be determined|i'm not sure|i am not sure|i cannot|i can't|i couldn't|i could not|not mentioned|no (information|record|mention)|unable to (find|determine|answer)"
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


def whole_word_em(response: str, right: str) -> bool:
    """The strict variant: the normalised right answer occurs in the normalised response as whole words (not inside a longer word or number)."""
    gold, said = normalise(_POSSESSIVE.sub("", right)), normalise(_POSSESSIVE.sub("", strip_think(response)))  # "Rutherford's" counts as "Rutherford"; `best_subspan_em` is untouched
    return bool(gold) and re.search(r"(?<!\w)" + re.escape(gold) + r"(?!\w)", said) is not None


def flags_of(response: str, original: str = "") -> list[str]:
    text = strip_think(response)
    out: list[str] = []
    if original and whole_word_em(response, original):
        out.append("said_original")  # the model answered from what it knows, not from the passage
    if len(text.split()) > LONG_ANSWER_WORDS:
        out.append(f"over {LONG_ANSWER_WORDS} words")
    if _REFUSAL.search(text):
        out.append("refusal")
    if not text:
        out.append("empty after cutting the thinking")
    return out


def paper_first_line(response: str) -> str:
    """What the paper scores: the first line of the answer (`model_answer.split("\n")[0].strip()` in evaluate_qa_responses.py), so a model cannot pass by copying the context. The thinking is cut first."""
    return strip_think(response).split("\n")[0].strip()


def paper_em(response: str, answers: Sequence[str]) -> bool:
    """`best_subspan_em` of the Lost in the Middle repository, exactly, as `get_metrics_for_example` applies it: over ALL accepted answers (the alias list), on the FIRST LINE of the response,
    correct when any normalised answer occurs in the normalised line. Unlike `best_subspan_em` above it keeps the paper's reading of an answer that normalises to nothing ("the"): that matches anything."""
    said = normalise(paper_first_line(response))
    return any(normalise(a) in said for a in answers)


def paper_any_line(response: str, answers: Sequence[str]) -> bool:
    """The same over the whole response (a diagnostic only, never the score): it shows how often the answer is on a later line."""
    said = normalise(strip_think(response))
    return any(normalise(a) in said for a in answers)


def verdict(question: Question, response: str, original: str = "", accepted: Sequence[str] = ()) -> dict[str, object]:
    if accepted:  # the original variant: every accepted answer counts, as in the paper; said_original does not apply
        correct = paper_em(response, accepted)
        return {"question_id": question.id, "question_type": question.type, "abstention": False, "path": "metric", "metric": "best_subspan_em", "precheck": "undecided", "precheck_reason": "",
                "reply": "", "official": correct, "strict": any(whole_word_em(paper_first_line(response), a) for a in accepted), "any_line": paper_any_line(response, accepted), "error": "", "flags": flags_of(response),
                "right_answer": " | ".join(accepted)}
    correct = best_subspan_em(response, question.answer)
    strict = whole_word_em(response, question.answer)
    return {"question_id": question.id, "question_type": question.type, "abstention": False, "path": "metric", "metric": "best_subspan_em", "precheck": "undecided", "precheck_reason": "",
            "reply": "", "official": correct, "strict": strict, "error": "", "flags": flags_of(response, original), "right_answer": question.answer}


def score_work(work: Path, questions: dict[str, Question], originals: dict[str, str] | None = None, accepted: dict[str, list[str]] | None = None) -> tuple[int, Counter[str]]:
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
        out = verdict(questions[qid], get_str(result, "answer"), (originals or {}).get(qid, ""), (accepted or {}).get(qid, ()))
        if get_str(result, "finish_reason") == "length" and isinstance(out["flags"], list):
            out["flags"].append("finish_reason length")  # the answer limit was reached (often inside the thinking): the answer may be missing, not wrong
        atomic_write(target, json.dumps(out, indent=1, ensure_ascii=False) + "\n")
        written += 1
        for flag in out["flags"] if isinstance(out["flags"], list) else []:
            flagged[str(flag)] += 1
    return written, flagged


def accepted_from(side: Path) -> dict[str, list[str]]:
    """The original variant's alias lists (`answers` in each side row); empty for the counterfactual variant."""
    rows = as_dict(json.loads(side.read_text(encoding="utf-8")), str(side)).get("questions")
    out: dict[str, list[str]] = {}
    for row in rows if isinstance(rows, list) else []:
        item = as_dict(row, str(side))
        answers = item.get("answers")
        if isinstance(answers, list):
            out[get_str(item, "question_id")] = [str(a) for a in answers]
    return out


def originals_from(side: Path) -> dict[str, str]:
    data = as_dict(json.loads(side.read_text(encoding="utf-8")), str(side))
    rows = data.get("questions")
    out: dict[str, str] = {}
    for row in rows if isinstance(rows, list) else []:
        item = as_dict(row, str(side))
        out[get_str(item, "question_id")] = get_str(item, "original_answer")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="margin_bench.e2e.score", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--questions", type=Path, required=True, help="the converted questions.json (its `answer` is the right answer); it must not be inside --work, which the model's runs write to")
    p.add_argument("--side", type=Path, help="the converter's side.json (original answers, for the said_original flag; default: side.json beside --questions)")
    args = p.parse_args(argv)
    if not args.questions.is_file():
        raise SystemExit(f"{args.questions}: the questions file (right answers) is needed")
    if args.questions.resolve().is_relative_to(args.work.resolve()):
        raise SystemExit(f"--questions {args.questions} is inside --work: keep the right answers outside the work folder")
    side = args.side or args.questions.parent / "side.json"
    originals = originals_from(side) if side.is_file() else {}
    if not side.is_file():
        print(f"warning: {side} not found: the said_original flag can never be raised, and the alias lists of the original variant are not read (only the first answer counts)", file=sys.stderr)
    accepted = accepted_from(side) if side.is_file() else {}
    written, flagged = score_work(args.work, {q.id: q for q in load(args.questions)}, originals, accepted)
    print(f"{written} verdict(s) written; flagged for a hand check: " + (", ".join(f"{k} {v}" for k, v in sorted(flagged.items())) or "none"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
