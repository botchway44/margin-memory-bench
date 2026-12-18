"""The owner's hand labels: a blind, seeded, stratified sample out of the judged answers, and reading his labels back.

`export_sample` writes four files into a folder:
    sample-blind.jsonl     one line per answer: id, question_type, question, gold_answer, model_answer. No label, no arm, no judge output.
    sample-sheet.md        the same, as plain readable text, one block per answer
    labels-template.csv    `id,label` with the label empty; fill each with yes or no (also y/n/1/0/true/false)
    sample-key.json        id -> question id, arm, type and the judge's two labels. For the agreement step. Do not open it before labelling.
The draw is balanced over (question type, arm): strata in turn, one answer each, until `n` (default 40) are taken; every choice comes from `random.Random(seed)`.
Ids are a hash of question id, arm and answer, so the same answer has the same id in every export.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from ..jsonx import ShapeError, as_dict, as_str, parse_object

SAMPLE_SIZE = 40
SEED = 20261217
YES = frozenset({"yes", "y", "1", "true"})
NO = frozenset({"no", "n", "0", "false"})


@dataclass(frozen=True)
class Judged:
    """One judged answer, as the run keeps it."""
    question_id: str
    arm: str
    question_type: str
    question: str
    gold: str
    response: str
    official: bool
    strict: bool

    @property
    def sample_id(self) -> str:
        return "h" + hashlib.sha256(f"{self.question_id}\x00{self.arm}\x00{self.response}".encode()).hexdigest()[:8]


def stratified_sample(rows: list[Judged], n: int = SAMPLE_SIZE, seed: int = SEED) -> list[Judged]:
    rng = random.Random(seed)
    strata: dict[tuple[str, str], list[Judged]] = defaultdict(list)
    for row in sorted(rows, key=lambda r: (r.question_type, r.arm, r.question_id, r.response)):
        strata[(row.question_type, row.arm)].append(row)
    for key in sorted(strata):
        rng.shuffle(strata[key])
    keys = sorted(strata)
    chosen: list[Judged] = []
    while len(chosen) < n and any(strata.values()):
        order = [k for k in keys if strata[k]]
        rng.shuffle(order)
        for key in order:
            if len(chosen) < n:
                chosen.append(strata[key].pop())
    rng.shuffle(chosen)
    return chosen


def export_sample(rows: list[Judged], folder: Path, n: int = SAMPLE_SIZE, seed: int = SEED) -> list[Judged]:
    sample = stratified_sample(rows, n, seed)
    ids = [r.sample_id for r in sample]
    if len(set(ids)) != len(ids):
        raise ShapeError("two sampled answers have the same id (same question, arm and answer twice)")
    folder.mkdir(parents=True, exist_ok=True)
    blind = [{"id": r.sample_id, "question_type": r.question_type, "question": r.question, "gold_answer": r.gold, "model_answer": r.response} for r in sample]
    (folder / "sample-blind.jsonl").write_text("".join(json.dumps(b, ensure_ascii=False) + "\n" for b in blind), encoding="utf-8")
    sheet = [f"# Hand labels: {len(sample)} answers\n", "For each answer write yes or no in labels-template.csv (same id). Yes means the model's answer is correct against the gold answer.\n"]
    for number, b in enumerate(blind, 1):
        sheet.append(f"## {number}. {b['id']} ({b['question_type']})\n\nQuestion: {b['question']}\n\nGold answer: {b['gold_answer']}\n\nModel answer: {b['model_answer']}\n\nYour label: ____\n")
    (folder / "sample-sheet.md").write_text("\n".join(sheet), encoding="utf-8")
    with (folder / "labels-template.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "label"])
        writer.writerows([[r.sample_id, ""] for r in sample])
    key = {r.sample_id: {"question_id": r.question_id, "arm": r.arm, "question_type": r.question_type, "official": r.official, "strict": r.strict} for r in sample}
    (folder / "sample-key.json").write_text(json.dumps(key, indent=1, sort_keys=True), encoding="utf-8")
    return sample


def read_labels(path: Path, expected_ids: list[str]) -> dict[str, bool]:
    """Every expected id must be labelled yes or no; an empty, unknown or repeated label is an error that names the ids."""
    labels: dict[str, bool] = {}
    problems: list[str] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            sid, raw = (row.get("id") or "").strip(), (row.get("label") or "").strip().lower()
            if sid in labels:
                problems.append(f"{sid}: labelled twice")
            elif sid not in expected_ids:
                problems.append(f"{sid}: not in the sample")
            elif raw in YES:
                labels[sid] = True
            elif raw in NO:
                labels[sid] = False
            else:
                problems.append(f"{sid}: label {raw!r} is not yes or no")
    problems += [f"{sid}: no label" for sid in expected_ids if sid not in labels and not any(p.startswith(f"{sid}:") for p in problems)]
    if problems:
        raise ShapeError("labels file is not usable: " + "; ".join(problems))
    return labels


def read_key(path: Path) -> dict[str, dict[str, object]]:
    return {sid: as_dict(value, sid) for sid, value in parse_object(path.read_text(encoding="utf-8"), "sample-key.json").items()}


def key_type(entry: dict[str, object]) -> str:
    return as_str(entry["question_type"], "question_type")


def key_label(entry: dict[str, object], which: str) -> bool:
    value = entry[which]
    if not isinstance(value, bool):
        raise ShapeError(f"key field {which} must be true or false")
    return value
