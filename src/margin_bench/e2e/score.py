"""`python -m margin_bench.e2e.score`: score every result file of a work folder WITHOUT a judge (Lost in the Middle, counterfactual variant).

    python -m margin_bench.e2e.score --work <work folder> --questions <converted questions.json> [--side <side.json>] [--metric litm|nolima]

The right answer of a question is its `answer` field in the converted file (the REPLACEMENT value, see longctx/convert_litm.py). The metric is `best_subspan_em` of the Lost in the Middle
repository (Liu et al. 2023, MIT, `src/lost_in_the_middle/metrics.py`): normalise as the SQuAD script does (lower case, no punctuation, no articles a/an/the, single spaces) and call the
response correct when the normalised right answer occurs in the normalised response. Ported here, not fetched; `<think>` blocks are cut out first.

For each `<work>/results/**/*.json` without a verdict it writes `<work>/judged/<same path>` in the shape analysis/outcomes.py reads (`path: "metric"`; `official` = best_subspan_em, `strict` = the same with whole words only) and
adds `flags` (also `said_original`: the response holds the ORIGINAL answer, i.e. it came from memory of the real world) for the answers a person should read: more than 40 words, or a refusal ("I don't know", "not mentioned", ...). It never starts a server.

`--metric nolima` (NoLiMa, see longctx/convert_nolima.py): the right answer is a character's name. `official` = `contains`: the normalised name occurs in the normalised response. `strict` = `contains` AND the response
names no OTHER character of the template's character set (read from side.json, never from the work folder), each as a whole word. Flags: more than 40 words, refusal, empty. The exact wording of the NoLiMa repository's
own check is not re-checked offline; this is the plain reading of "the right answer string occurs in the response".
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
    r"(?<!\w)(i (do not|don't|dont) know|no idea|unknown|cannot be determined|can't be determined|can not be determined|i'm not sure|i am not sure|i cannot|i can't|i couldn't|i could not|not mentioned|no (information|record|mention)|unable to (find|determine|answer)"
    r"|doesn't (say|mention|specify)|does not (say|mention|specify)|not (specified|provided|stated|available)|there is no|i have no)(?!\w)",  # whole words only: a name ending in "i" before "cannot", or "unknown" inside a longer word, is no refusal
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


def names_other(response: str, right: str, characters: Sequence[str]) -> list[str]:
    """The characters of the set, other than the right one, that the response names as whole words."""
    return [c for c in characters if normalise(c) != normalise(right) and whole_word_em(response, c)]


def verdict(question: Question, response: str, original: str = "", characters: Sequence[str] | None = None) -> dict[str, object]:
    correct = best_subspan_em(response, question.answer)
    strict = whole_word_em(response, question.answer)
    if characters is not None:  # NoLiMa: `contains`, and `strict` also fails when another character of the set is named
        others = names_other(response, question.answer, characters)
        strict = strict and not others
        flags = flags_of(response)
        if others:
            flags.append("names another character")
        return {"question_id": question.id, "question_type": question.type, "abstention": False, "path": "metric", "metric": "contains", "precheck": "undecided", "precheck_reason": "", "reply": "",
                "official": correct, "strict": strict, "error": "", "flags": flags, "right_answer": question.answer}
    return {"question_id": question.id, "question_type": question.type, "abstention": False, "path": "metric", "metric": "best_subspan_em", "precheck": "undecided", "precheck_reason": "",
            "reply": "", "official": correct, "strict": strict, "error": "", "flags": flags_of(response, original), "right_answer": question.answer}


def score_work(work: Path, questions: dict[str, Question], originals: dict[str, str] | None = None, characters: dict[str, list[str]] | None = None) -> tuple[int, Counter[str]]:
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
        out = verdict(questions[qid], get_str(result, "answer"), (originals or {}).get(qid, ""), None if characters is None else characters.get(qid, []))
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


def characters_from(side: Path) -> dict[str, list[str]]:
    """question id -> the character set of its needle template (NoLiMa side.json)."""
    data = as_dict(json.loads(side.read_text(encoding="utf-8")), str(side))
    rows = data.get("questions")
    out: dict[str, list[str]] = {}
    for row in rows if isinstance(rows, list) else []:
        item = as_dict(row, str(side))
        names = item.get("character_set")
        out[get_str(item, "question_id")] = [str(n) for n in names] if isinstance(names, list) else []
    return out


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="margin_bench.e2e.score", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--questions", type=Path, required=True, help="the converted questions.json (its `answer` is the right answer); it must not be inside --work, which the model's runs write to")
    p.add_argument("--side", type=Path, help="the converter's side.json (original answers, for the said_original flag; default: side.json beside --questions)")
    p.add_argument("--metric", choices=("litm", "nolima"), default="litm", help="litm: best_subspan_em (default); nolima: contains / strict over a character set (needs --side)")
    args = p.parse_args(argv)
    if not args.questions.is_file():
        raise SystemExit(f"{args.questions}: the questions file (right answers) is needed")
    if args.questions.resolve().is_relative_to(args.work.resolve()):
        raise SystemExit(f"--questions {args.questions} is inside --work: keep the right answers outside the work folder")
    side = args.side or args.questions.parent / "side.json"
    if side.resolve().is_relative_to(args.work.resolve()):
        raise SystemExit(f"--side {side} is inside --work: keep it outside the work folder")
    if args.metric == "nolima" and not side.is_file():
        raise SystemExit(f"{side}: the side file (character sets) is needed for --metric nolima")
    originals = originals_from(side) if side.is_file() and args.metric == "litm" else {}
    if args.metric == "litm" and not side.is_file():
        print(f"warning: {side} not found: the said_original flag can never be raised", file=sys.stderr)
    characters = characters_from(side) if args.metric == "nolima" else None
    written, flagged = score_work(args.work, {q.id: q for q in load(args.questions)}, originals, characters)
    print(f"{written} verdict(s) written; flagged for a hand check: " + (", ".join(f"{k} {v}" for k, v in sorted(flagged.items())) or "none"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
