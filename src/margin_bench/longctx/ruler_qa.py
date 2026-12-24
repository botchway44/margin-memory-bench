"""RULER `qa_2` (multi-hop question answering over HotpotQA, dev distractor setting).

RULER builds a document as `<title>\\n<sentences joined>` and a prompt from one question's own 10 paragraphs (2 gold, 8 distractors) padded with random other paragraphs.
Here a bundle is the paragraphs of 10 questions (their gold pairs and their own distractors, thinned at random when over the target) plus random paragraphs of other questions until the target size, in a seeded shuffle, one paragraph per user turn;
the 10 questions share that feed. BOTH gold paragraphs of a question sit inside the question's depth slot band (Latin square: one tenth of the feed), so a depth curve is a position curve.
A question is skipped when it cannot be scored sensibly: a yes/no or very short answer (the substring metric would match almost any reply), an answer not in either gold paragraph, a gold paragraph missing from its context,
an answer that appears in the question text (comparison questions name it), or a gold paragraph that another question of the bundle also uses as gold.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .convert_litm import BUNDLE, slot_order
from .ruler_common import QA_QUESTION, ConvertError, QSpec

MIN_ANSWER_CHARS = 3
Passage = tuple[str, str]  # (title, sentences joined as RULER does)


@dataclass(frozen=True)
class Hotpot:
    index: int
    question: str
    answer: str
    golds: tuple[Passage, Passage]
    own: tuple[Passage, ...]  # every paragraph of the question's context, golds included


def read(path: Path) -> list[object]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ConvertError(f"{path}: expected a list of HotpotQA questions")
    return data


def parse(index: int, raw: object) -> Hotpot | str:
    """The question, or the reason it is unusable."""
    if not isinstance(raw, dict):
        raise ConvertError(f"item {index}: not an object")
    question, answer, context, facts = raw.get("question"), raw.get("answer"), raw.get("context"), raw.get("supporting_facts")
    if not (isinstance(question, str) and isinstance(answer, str) and isinstance(context, list) and isinstance(facts, list)):
        raise ConvertError(f"item {index}: question, answer, context and supporting_facts are required")
    paragraphs: dict[str, Passage] = {}
    for entry in context:
        if not (isinstance(entry, list) and len(entry) == 2 and isinstance(entry[0], str) and isinstance(entry[1], list)):
            raise ConvertError(f"item {index}: a context entry must be [title, [sentences]]")
        paragraphs.setdefault(entry[0], (entry[0], "".join(str(s) for s in entry[1])))
    titles: list[str] = []
    for fact in facts:
        if isinstance(fact, list) and fact and isinstance(fact[0], str) and fact[0] not in titles:
            titles.append(fact[0])
    if len(titles) != 2:
        return "not exactly two supporting paragraphs"
    if any(t not in paragraphs for t in titles):
        return "a supporting paragraph is missing from the context"
    if answer.strip().casefold() in ("yes", "no") or len(answer.strip()) < MIN_ANSWER_CHARS:
        return "yes/no or very short answer"
    if answer.strip().casefold() in question.casefold():
        return "answer appears in the question"  # a comparison question names its answer: the metric would score the question's own words
    first, second = paragraphs[titles[0]], paragraphs[titles[1]]
    if answer.casefold() not in (first[0] + "\n" + first[1] + "\n" + second[0] + "\n" + second[1]).casefold():
        return "answer not in either gold paragraph"
    return Hotpot(index, question.strip(), answer.strip(), (first, second), tuple(paragraphs.values()))


def unit(passage: Passage) -> str:
    return f"Document:\n{passage[0]}\n{passage[1]}"


def build(number: int, seed: int, picked: list[Hotpot], spare: list[Hotpot], target_chars: int) -> tuple[list[str], list[QSpec], int]:
    """The units, the 10 specs, and how many padding paragraphs were added."""
    rng = random.Random(f"{seed}:qa:{number}")
    golds = {p for h in picked for p in h.golds}
    seen: set[Passage] = set(golds)
    others: list[Passage] = []
    for h in picked:
        for p in h.own:
            if p not in seen:
                seen.add(p)
                others.append(p)
    chars = sum(len(unit(p)) for p in [*golds, *others])
    while chars > target_chars and others:  # a bundle over the target loses random distractors (never a gold paragraph)
        chars -= len(unit(others.pop(rng.randrange(len(others)))))
    padding = 0
    for p in (p for s in spare for p in s.own):  # one paragraph at a time, stopping at the target
        if chars >= target_chars:
            break
        if p not in seen:
            seen.add(p)
            others.append(p)
            chars += len(unit(p))
            padding += 1
    rng.shuffle(others)
    total = len(others) + len(golds)
    slots = slot_order(number)
    where: dict[Passage, int] = {}
    for h, slot in zip(picked, slots):  # BOTH gold paragraphs of a question sit inside its slot's band, in random order
        low, high = slot * total // BUNDLE, (slot + 1) * total // BUNDLE - 1
        pair = rng.sample(range(low, high + 1), 2)
        for passage, position in zip(h.golds, pair):
            where[passage] = position
    at = {position: passage for passage, position in where.items()}
    rest = iter(others)
    units = [unit(at[p]) if p in at else unit(next(rest)) for p in range(total)]
    specs: list[QSpec] = []
    span = max(total - 1, 1)
    for h, slot in zip(picked, slots):
        first, second = where[h.golds[0]], where[h.golds[1]]
        low, high = min(first, second), max(first, second)
        extra: dict[str, object] = {"hotpot_index": h.index, "depth_slot": slot, "gold_position": low, "second_gold_position": high, "passages_in_bundle": total, "depth": round((low + high) / 2 / span, 3),
                                    "min_depth": round(low / span, 3), "max_depth": round(high / span, 3)}
        specs.append(QSpec(QA_QUESTION.format(query=h.question.rstrip()), "qa_2", (h.answer,), frozenset({first, second}), (), extra))
    return units, specs, padding


def accept(candidate: Hotpot, taken: list[Hotpot], skips: Counter[str]) -> bool:
    """A question is taken unless one of its gold paragraphs is already a gold paragraph of the bundle."""
    used = {p for h in taken for p in h.golds}
    if any(p in used for p in candidate.golds):
        skips["gold paragraph shared with another question of the bundle"] += 1
        return False
    return True

