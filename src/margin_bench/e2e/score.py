"""`python -m margin_bench.e2e.score`: score every result file of a work folder WITHOUT a judge (Lost in the Middle, counterfactual variant; RULER qa_2 and vt).

    python -m margin_bench.e2e.score --work <work folder> --questions <converted questions.json> [--side <side.json>]

The right answer of a question is its `answer` field in the converted file (the REPLACEMENT value, see longctx/convert_litm.py). The metric is `best_subspan_em` of the Lost in the Middle
repository (Liu et al. 2023, MIT, `src/lost_in_the_middle/metrics.py`): normalise as the SQuAD script does (lower case, no punctuation, no articles a/an/the, single spaces) and call the
response correct when the normalised right answer occurs in the normalised response. Ported here, not fetched; `<think>` blocks are cut out first.

For each `<work>/results/**/*.json` without a verdict it writes `<work>/judged/<same path>` in the shape analysis/outcomes.py reads (`path: "metric"`; `official` = best_subspan_em, `strict` = the same with whole words only) and
adds `flags` (also `said_original`: the response holds the ORIGINAL answer, i.e. it came from memory of the real world) for the answers a person should read: more than 40 words, or a refusal ("I don't know", "not mentioned", ...). It never starts a server.

RULER (qa_2 and vt; see longctx/convert_ruler.py): the right answers are the `accepted` list of the question's row in side.json only (the questions file has an empty `answer`), and the metric is RULER's own, ported from
`scripts/eval/synthetic/constants.py`: `string_match_part` (qa_2: 1 when any accepted answer occurs in the response, lower-cased substring, no normalisation) or `string_match_all` (vt: the fraction of the variable names that occur).
The verdict adds `score` (that value); `official` means a full score, `strict` the same with whole words only and, for vt, no name of another chain of the feed (`extra_variables`; RULER's metric cannot see them, so `official` alone can be gamed by listing every name).
"""

from __future__ import annotations

import argparse
import json
import re
import string
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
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


@dataclass(frozen=True)
class Right:
    """The right answers of a RULER question (from side.json only) and the metric RULER scores the task with."""

    metric: str  # string_match_part (qa_2: any accepted answer) or string_match_all (vt: every variable name)
    accepted: tuple[str, ...]
    decoys: tuple[str, ...] = ()  # vt: the variable names of the OTHER chains in the same feed; naming one in the reply is a wrong answer RULER's metric does not see


def found(response: str, needle: str) -> bool:
    """RULER's test, ported unchanged: `needle.lower() in response.lower()` (no normalisation); `<think>` blocks are cut out first."""
    return needle.lower() in strip_think(response).lower()


def found_whole(response: str, needle: str) -> bool:
    return re.search(r"(?<!\w)" + re.escape(needle.lower()) + r"(?!\w)", strip_think(response).lower()) is not None


def extra_variables(response: str, right: Right) -> int:
    """How many decoy names (variables of other chains of the feed) the response names."""
    return sum(1 for d in right.decoys if found_whole(response, d))


def ruler_score(response: str, right: Right, whole: bool = False) -> float:
    """RULER's `string_match_part` (1.0 when any accepted answer occurs, else 0.0) or `string_match_all` (the fraction of the accepted answers that occur), for one prediction."""
    test = found_whole if whole else found
    hits = [1.0 if test(response, a) else 0.0 for a in right.accepted]
    if not hits:
        raise ValueError("a question needs at least one accepted answer")
    if right.metric == "string_match_part":
        return max(hits)
    if right.metric == "string_match_all":
        return sum(hits) / len(hits)
    raise ValueError(f"unknown RULER metric {right.metric!r}")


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


def ruler_verdict(question: Question, response: str, right: Right) -> dict[str, object]:
    """`official`: RULER's own test, a full score (qa_2: an accepted answer occurs; vt: every variable occurs). It cannot see extras: a reply that lists every variable of the feed scores 1.0.
    `score` is RULER's per-question value (vt: the fraction). `strict`: whole words and, for vt, NO decoy name (`extra_variables` = 0). Report both."""
    score = ruler_score(response, right)
    extras = extra_variables(response, right)
    flags = flags_of(response) + (["extra_variables"] if extras else [])
    return {"question_id": question.id, "question_type": question.type, "abstention": False, "path": "metric", "metric": right.metric, "precheck": "undecided", "precheck_reason": "",
            "reply": "", "official": score >= 1.0, "strict": ruler_score(response, right, whole=True) >= 1.0 and extras == 0, "score": score, "extra_variables": extras, "error": "", "flags": flags, "right_answer": ", ".join(right.accepted)}


def verdict(question: Question, response: str, original: str = "") -> dict[str, object]:
    correct = best_subspan_em(response, question.answer)
    strict = whole_word_em(response, question.answer)
    return {"question_id": question.id, "question_type": question.type, "abstention": False, "path": "metric", "metric": "best_subspan_em", "precheck": "undecided", "precheck_reason": "",
            "reply": "", "official": correct, "strict": strict, "error": "", "flags": flags_of(response, original), "right_answer": question.answer}


def score_work(work: Path, questions: dict[str, Question], originals: dict[str, str] | None = None, rights: dict[str, Right] | None = None) -> tuple[int, Counter[str]]:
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
        right = (rights or {}).get(qid)
        out = ruler_verdict(questions[qid], get_str(result, "answer"), right) if right else verdict(questions[qid], get_str(result, "answer"), (originals or {}).get(qid, ""))
        atomic_write(target, json.dumps(out, indent=1, ensure_ascii=False) + "\n")
        written += 1
        for flag in out["flags"] if isinstance(out["flags"], list) else []:
            flagged[str(flag)] += 1
    return written, flagged


def originals_from(side: Path) -> dict[str, str]:
    data = as_dict(json.loads(side.read_text(encoding="utf-8")), str(side))
    rows = data.get("questions")
    out: dict[str, str] = {}
    for row in rows if isinstance(rows, list) else []:
        item = as_dict(row, str(side))
        out[get_str(item, "question_id")] = get_str(item, "original_answer")
    return out


def rights_from(side: Path) -> dict[str, Right]:
    """The RULER questions of a side.json (rows with a `metric`); empty for the Lost in the Middle file."""
    data = as_dict(json.loads(side.read_text(encoding="utf-8")), str(side))
    rows = data.get("questions")
    out: dict[str, Right] = {}
    for row in rows if isinstance(rows, list) else []:
        item = as_dict(row, str(side))
        accepted = item.get("accepted")
        decoys = item.get("decoys", [])
        if "metric" in item and isinstance(accepted, list) and all(isinstance(a, str) for a in accepted) and isinstance(decoys, list):
            if not accepted:
                raise SystemExit(f"{side}: question {get_str(item, 'question_id')} has an empty `accepted` list")
            out[get_str(item, "question_id")] = Right(get_str(item, "metric"), tuple(str(a) for a in accepted), tuple(str(d) for d in decoys))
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
    if side.resolve().is_relative_to(args.work.resolve()):
        raise SystemExit(f"--side {side} is inside --work: keep the right answers outside the work folder")
    originals = originals_from(side) if side.is_file() else {}
    if not side.is_file():
        print(f"warning: {side} not found: the said_original flag can never be raised", file=sys.stderr)
    rights = rights_from(side) if side.is_file() else {}
    questions = {q.id: q for q in load(args.questions)}
    missing = [qid for qid, q in questions.items() if not q.answer and qid not in rights]
    if missing:
        raise SystemExit(f"{len(missing)} question(s) have no answer in {args.questions} and no accepted answers in {side}: the right answers are needed (side.json beside the questions, or --side)")
    written, flagged = score_work(args.work, questions, originals, rights)
    print(f"{written} verdict(s) written; flagged for a hand check: " + (", ".join(f"{k} {v}" for k, v in sorted(flagged.items())) or "none"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
