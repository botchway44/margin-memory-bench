"""Result files + judge verdicts -> per-question outcomes.

Layout under the work folder (S1's `results.Key.relative`, mirrored for the judge):

    results/bg-<on|off>/mode<M>/<W>/<arm>/<qid>.r<k>.json     the answer (S1's Result)
    judged/bg-<on|off>/mode<M>/<W>/<arm>/<qid>.r<k>.json      the judge's Verdict (judge.Verdict.as_json: `official` and `strict` are booleans)

A result with no verdict is counted as unjudged and left out of every accuracy (never counted wrong). Analysis uses repeat 1 (plan section 4, decided before any run).
The reference arms (floor, oracle, paper-oracle) are stored as Mode 1 whatever Mode the Margin arm ran in, so `cell()` looks them up there.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..arms import is_reference
from ..jsonx import ShapeError, as_dict, get_int, get_str

ORACLE_WINDOW = 65_536  # the plan fixes the oracle at 64K


@dataclass(frozen=True)
class Outcome:
    qid: str
    qtype: str
    abstention: bool
    correct: bool
    result: dict[str, object]


Cell = tuple[str, int, int]  # (arm, mode, window)


def cell(arm: str, mode: int, window: int) -> Cell:
    """The key of an arm's results: a reference arm is always Mode 1."""
    return (arm, 1 if is_reference(arm) else mode, window)


@dataclass
class Outcomes:
    cells: dict[Cell, dict[str, Outcome]] = field(default_factory=dict)
    unjudged: dict[Cell, list[str]] = field(default_factory=dict)
    judge_errors: dict[Cell, list[str]] = field(default_factory=dict)  # the judge's reply was unusable (verdict `path: "error"`): left out and counted
    failed: dict[Cell, list[str]] = field(default_factory=dict)  # dropped after two failed attempts: a record in failed/, no result file
    too_long: dict[Cell, list[str]] = field(default_factory=dict)  # the part of `failed` whose prompt did not fit the window (reason prompt_too_long): never attempted, counted once
    ended: dict[Cell, int] = field(default_factory=dict)  # answers whose run ended early (turn_limit, loop, stalled): a recorded model outcome, counted per cell
    attempted: dict[Cell, int] = field(default_factory=dict)  # result files plus dropped records of the cell: the denominator of the share dropped

    def attempted_of(self, key: Cell) -> int:
        return self.attempted.get(key) or len(self.cells.get(key, {})) + len(self.failed.get(key, [])) + len(self.unjudged.get(key, [])) + len(self.judge_errors.get(key, []))

    def get(self, key: Cell) -> dict[str, Outcome]:
        return self.cells.get(key, {})

    def common(self) -> tuple[frozenset[str], dict[str, list[str]]]:
        """The questions present AND judged in every cell, and for each other question why it is out (one line per cell it is missing from).
        The headline tables use only the common set, so every arm is scored on the same questions: a question missing from one arm is left out of all, never counted wrong."""
        if not self.cells:
            return frozenset(), {}
        every = set.intersection(*(set(v) for v in self.cells.values()))
        seen = set().union(*(set(v) for v in self.cells.values()), *(set(v) for v in self.failed.values()), *(set(v) for v in self.unjudged.values()), *(set(v) for v in self.judge_errors.values()))
        why: dict[str, list[str]] = {}
        for qid in sorted(seen - every):
            for key in sorted(set(self.cells) | set(self.failed) | set(self.unjudged) | set(self.judge_errors)):
                if qid in self.cells.get(key, {}):
                    continue
                reason = "prompt did not fit the window (not attempted)" if qid in self.too_long.get(key, []) else "failed twice (dropped)" if qid in self.failed.get(key, []) else "no judge verdict" if qid in self.unjudged.get(key, []) else "judge reply unusable" if qid in self.judge_errors.get(key, []) else "no result"
                why.setdefault(qid, []).append(f"{reason} in {key[0]} mode {key[1]} {key[2] // 1024}K")
        return frozenset(every), why

    def restricted(self) -> Outcomes:
        """The same outcomes with every cell cut to the common question set."""
        keep, _ = self.common()
        return Outcomes({k: {q: o for q, o in v.items() if q in keep} for k, v in self.cells.items()}, unjudged=self.unjudged, judge_errors=self.judge_errors, failed=self.failed, too_long=self.too_long, attempted=self.attempted, ended=self.ended)

    def arms(self) -> list[str]:
        return sorted({k[0] for k in self.cells})

    def windows(self, arm: str, mode: int) -> list[int]:
        return sorted({k[2] for k in self.cells if k[0] == arm and k[1] == (1 if is_reference(arm) else mode)})


def accuracy(outcomes: dict[str, Outcome]) -> float | None:
    return sum(o.correct for o in outcomes.values()) / len(outcomes) if outcomes else None


def _parse_name(name: str) -> tuple[str, int] | None:
    stem = name.removesuffix(".json")
    qid, _, repeat = stem.rpartition(".r")
    return (qid, int(repeat)) if qid and repeat.isdigit() else None


def load(work: Path, label: str = "official", background: str = "off", repeat: int = 1) -> Outcomes:
    if label not in ("official", "strict"):
        raise ValueError("label must be official or strict")
    out = Outcomes()
    base = work / "results" / f"bg-{background}"
    for path in sorted(base.glob("mode*/*/*/*.json")):
        parsed = _parse_name(path.name)
        if parsed is None or parsed[1] != repeat:
            continue
        mode_dir, window_dir, arm = path.parents[2].name, path.parents[1].name, path.parent.name
        key: Cell = (arm, int(mode_dir.removeprefix("mode")), int(window_dir))
        out.attempted[key] = out.attempted.get(key, 0) + 1
        result = as_dict(json.loads(path.read_text(encoding="utf-8")), str(path))
        if result.get("ended_early") is True:
            out.ended[key] = out.ended.get(key, 0) + 1
        verdict_path = work / "judged" / path.relative_to(work / "results")
        if not verdict_path.is_file():
            out.unjudged.setdefault(key, []).append(parsed[0])
            continue
        verdict = as_dict(json.loads(verdict_path.read_text(encoding="utf-8")), str(verdict_path))
        if get_str(verdict, "path") == "error":
            out.judge_errors.setdefault(key, []).append(parsed[0])
            continue
        flag = verdict.get(label)
        if not isinstance(flag, bool):
            raise ShapeError(f"{verdict_path}: `{label}` must be true or false")
        out.cells.setdefault(key, {})[parsed[0]] = Outcome(parsed[0], get_str(result, "qtype"), result.get("abstention") is True, flag, result)
    failed_base = work / "failed" / f"bg-{background}"
    for path in sorted(failed_base.glob("mode*/*/*/*.json")):
        parsed = _parse_name(path.name)
        if parsed is not None and parsed[1] == repeat and not (work / "results" / path.relative_to(work / "failed")).is_file():
            failed_key: Cell = (path.parent.name, int(path.parents[2].name.removeprefix("mode")), int(path.parents[1].name))
            out.failed.setdefault(failed_key, []).append(parsed[0])
            if get_str(as_dict(json.loads(path.read_text(encoding="utf-8")), str(path)), "reason") == "prompt_too_long":
                out.too_long.setdefault(failed_key, []).append(parsed[0])
            out.attempted[failed_key] = out.attempted.get(failed_key, 0) + 1
    return out


@dataclass(frozen=True)
class Paired:
    """Two cells over the questions both have: aligned lists and the discordant counts."""

    qids: tuple[str, ...]
    a: tuple[bool, ...]
    b: tuple[bool, ...]

    @property
    def n(self) -> int:
        return len(self.qids)

    @property
    def only_a(self) -> int:
        return sum(1 for x, y in zip(self.a, self.b) if x and not y)

    @property
    def only_b(self) -> int:
        return sum(1 for x, y in zip(self.a, self.b) if y and not x)


def pair(a: dict[str, Outcome], b: dict[str, Outcome], only: frozenset[str] | None = None) -> Paired:
    ids = sorted(q for q in a.keys() & b.keys() if only is None or q in only)
    return Paired(tuple(ids), tuple(a[q].correct for q in ids), tuple(b[q].correct for q in ids))


def calls_of(result: dict[str, object]) -> list[dict[str, object]]:
    raw = result.get("tool_calls")
    return [as_dict(c, "tool call") for c in raw] if isinstance(raw, list) else []


def cost_of(result: dict[str, object]) -> dict[str, int]:
    ms = result.get("ms")
    stages = as_dict(ms, "ms") if isinstance(ms, dict) else {}
    return {k: get_int(stages, k) for k in ("feed", "ask")}


def live_of(result: dict[str, object]) -> bool | None:
    """`evidence_live_at_question` of a result file: True or False, None when the field is missing (an older file) or null."""
    value = result.get("evidence_live_at_question")
    return value if isinstance(value, bool) else None


def evidence_tool_of(result: dict[str, object]) -> str | None:
    """`evidence_tool`: the tool name, "" when measured and no tool held the evidence, None when missing or null."""
    value = result.get("evidence_tool")
    return value if isinstance(value, str) else None
