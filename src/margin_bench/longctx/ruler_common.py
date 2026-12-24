"""What the two RULER tasks share: the pinned source of the task definitions, the question wording, and the feed layout (units -> sessions -> LongMemEval-shaped questions).

RULER (Hsieh et al. 2024, NVIDIA, code Apache-2.0). The task templates and the two metrics below were read from the public repository at the pinned commit; nothing is run from it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

from .convert_litm import FIRST_DAY, SESSION_TURNS, est_tokens, inside_git, stamp

RULER_REPO = "https://github.com/NVIDIA/RULER"
RULER_COMMIT = "db43f92ff634bbce1c33d1fb15858aec4bba509a"
RULER_FILES = {  # path in the repository -> sha256 of the file as fetched from raw.githubusercontent.com AT RULER_COMMIT (re-checked at that commit, not at main)
    "scripts/data/synthetic/constants.py": "6296e901d495ec6200dc3f68993ea13d8282e3c0dbe1a8c47967f111105d1fde",
    "scripts/data/synthetic/qa.py": "f00c0b59cf8698e90831bbf461c2c4f40f2a30f2469534c27455808c717281d0",
    "scripts/data/synthetic/variable_tracking.py": "9aac483420e158d116ab63fc43b9606bdb284ac0c053288c30776d5c365530e5",
    "scripts/eval/synthetic/constants.py": "6740467c17b8dc06b6b30f4f97e54ce8de81db0dd879f1538d0b6b5727f4bd5f",
    "scripts/synthetic.yaml": "34bc71dcacdc41a829a170f04b528fbf48d62c616338005ab4991680fbf8cb0b",
}
# What scripts/synthetic.yaml at that commit says about the two tasks (read, not run): qa_2 = task qa, dataset hotpotqa; vt = task variable_tracking, type_haystack noise, num_chains 1, num_hops 4.
RULER_SETTINGS = {"qa_2": {"task": "qa", "dataset": "hotpotqa"}, "vt": {"task": "variable_tracking", "type_haystack": "noise", "num_chains": 1, "num_hops": 4}}

# The wording of RULER's templates, adapted only where the text is read from a chat history instead of sitting in the prompt ("given documents" -> "the documents you were given earlier").
QA_QUESTION = "Answer the question based on the documents you were given earlier. Only give me the answer and do not output any other words. Question: {query}"
VT_QUESTION = "Question: Find all variables that are assigned the value {query} in the text you were given earlier. Give only the variable names, separated by commas, and no other words."
METRICS = {"qa_2": "string_match_part", "vt": "string_match_all"}


class ConvertError(ValueError):
    """The data is not shaped as the converter expects, or the output folder is not allowed."""


@dataclass(frozen=True)
class QSpec:
    """One question of a bundle: what is asked, what counts as right (side.json only), and which units of the feed carry the evidence."""

    text: str
    task: str
    accepted: tuple[str, ...]
    flagged: frozenset[int]  # indexes of the units that hold the evidence
    decoys: tuple[str, ...] = ()  # vt: names of the other chains of the feed, which a right answer must not list
    extra: dict[str, object] = field(default_factory=dict)


def assemble(feed_id: str, units: list[str], specs: list[QSpec], tag: str) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    """Units become user turns (assistant: `Noted.`), `SESSION_TURNS` to a session; every question gets the identical sessions and its own `has_answer` flags.

    The right answers are NOT written to questions.json (its `answer` is empty): they go to the side rows only.
    """
    sessions = [units[i : i + SESSION_TURNS] for i in range(0, len(units), SESSION_TURNS)]
    ids = [f"s{n + 1:03d}" for n in range(len(sessions))]
    dates = [stamp(FIRST_DAY + timedelta(days=n)) for n in range(len(sessions))]
    question_date = stamp(FIRST_DAY + timedelta(days=len(sessions) + 1))
    questions: list[dict[str, object]] = []
    side: list[dict[str, object]] = []
    for i, spec in enumerate(specs):
        chats = [[t for k, text in enumerate(chunk) for t in _turns(text, n * SESSION_TURNS + k in spec.flagged)] for n, chunk in enumerate(sessions)]
        gold_sessions = sorted({ids[u // SESSION_TURNS] for u in spec.flagged})
        qid = f"{feed_id}-q{i + 1:02d}"
        questions.append({"question_id": qid, "feed_id": feed_id, "question_type": tag, "question": spec.text, "question_date": question_date, "answer": "",
                          "haystack_session_ids": ids, "haystack_dates": dates, "haystack_sessions": chats, "answer_session_ids": gold_sessions})
        elsewhere = sum(1 for k, u in enumerate(units) if k not in spec.flagged and any(a.lower() in u.lower() for a in spec.accepted))  # units that hold an accepted answer but carry no flag
        side.append({"question_id": qid, "bundle": feed_id, "task": spec.task, "metric": METRICS[spec.task], "accepted": list(spec.accepted), "decoys": list(spec.decoys), "units_in_bundle": len(units),
                     "answer_in_other_units": elsewhere, **spec.extra})
    info: dict[str, object] = {"bundle": feed_id, "task": tag, "units": len(units), "sessions": len(sessions), "tokens_estimate": est_tokens("x" * sum(len(u) for u in units))}
    return questions, side, info


def _turns(text: str, flag: bool) -> list[dict[str, object]]:
    return [{"role": "user", "content": text, "has_answer": flag}, {"role": "assistant", "content": "Noted.", "has_answer": False}]


def refuse_inside_git(out: Path) -> None:
    if inside_git(out):
        raise SystemExit(f"--out {out} is inside a git checkout: the converted data stays outside the repo")
