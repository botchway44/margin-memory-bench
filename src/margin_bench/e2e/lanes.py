"""Lanes: benchmarks that live in another package and run through this shared runner.

The runner knows LongMemEval. A lane (Lost in the Middle, RULER, NoLiMa, ...) is a package that converts its data into the LongMemEval file shape and plugs these into the runner,
through ONE `Lane` value, without the runner naming the lane anywhere:

    arms       single-call arms (the prompt goes to the chat server as one message, no store, no tools; like `paper-oracle`): name -> the label used in the tables
    prompt     the exact prompt of one of those arms for one question of the lane (`claims` says which questions are the lane's)
    metrics    scorers for `python -m margin_bench.e2e.score --metric <name>`
    revealing  words a --work path must not hold (the chat model sees the fed store's path); a word matches whole tokens only (`vt`, not `devtools`)
    source     the dataset label of a converted file (read from its side.json `settings`)

Everything else a lane needs (the paper-style fit check, once-per-question rules, a control sample, preflight refusals) is an optional field with a default that does nothing.
A package offers its lane through the entry point group `margin_bench.lanes`: an entry whose target is a function that returns a `Lane` (or a list of them: one package may hold several lanes). `load_installed()` registers every installed one;
`register()` takes a `Lane` directly (the tests use it). Nothing is loaded unless something calls one of these, so the runner alone behaves exactly as before.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path

from margin_bench.retrieval.longmemeval import Question

ENTRY_POINT_GROUP = "margin_bench.lanes"

Scorer = Callable[[Question, dict[str, object]], dict[str, object]]  # (question, the result file's content) -> the verdict written to judged/
MetricFactory = Callable[[Mapping[str, Question], Path | None], Scorer]  # (every question, the side file or None) -> a scorer


@dataclass(frozen=True)
class Lane:
    name: str
    claims: Callable[[Question], bool] = lambda question: False
    arms: Mapping[str, str] = field(default_factory=dict)
    prompt: Callable[[Question, str], str] | None = None  # (question, arm) -> the prompt; called for every single-call arm (and `paper-oracle`) of a question the lane claims
    max_tokens: int | None = None  # the default answer limit for the lane's questions (`--paper-max-tokens` overrides it)
    wanted: Callable[[Question, str, frozenset[str] | None], bool] | None = None  # (question, arm, control ids) -> is this call worth making
    control: Callable[[list[Question], int], frozenset[str]] | None = None  # (the lane's questions, --control-sample) -> the ids the control arms run on
    preflight: Callable[[list[Question], list[str], argparse.Namespace, frozenset[str] | None], str] | None = None  # may raise SystemExit; returns a line to print ('' for none)
    metrics: Mapping[str, MetricFactory] = field(default_factory=dict)
    revealing: tuple[str, ...] = ()  # a word matches only as a whole token
    chars_per_token: float | None = None  # the lane's own estimate for its prompts' size (the fit check); None: the runner's 3.5
    package: str = ""  # the installed distribution that offers the lane (its version is recorded in a run's settings)
    describe: str = ""  # how a result file's notes name the lane's prompt ("the Lost in the Middle paper's QA prompt"); default: "the <name> lane's single-call prompt"
    source: Callable[[Mapping[str, object]], str | None] | None = None  # (side.json `settings`) -> the dataset label, or None when the file is not this lane's


ARM_NAME = re.compile(r"[a-z0-9][a-z0-9-]*")
_LANES: dict[str, Lane] = {}
_LOADED = False


class LaneError(ValueError):
    """A lane clashes with a built-in or an earlier lane."""


def register(lane: Lane) -> None:
    """Add a lane. Registering the same value twice is a no-op; a second lane with the same name, an arm that is taken, or a metric that is taken is refused."""
    for arm in lane.arms:
        if not ARM_NAME.fullmatch(arm):
            raise LaneError(f"lane {lane.name!r}: arm name {arm!r} must match {ARM_NAME.pattern} (it becomes a result folder name)")
    if lane.chars_per_token is not None and lane.chars_per_token <= 0:
        raise LaneError(f"lane {lane.name!r}: chars_per_token must be above 0, not {lane.chars_per_token}")
    known = _LANES.get(lane.name)
    if known is lane:
        return
    if known is not None:
        raise LaneError(f"lane {lane.name!r} is already registered")
    from .arms import ARMS  # late: arms imports this module

    taken = {*ARMS, *arm_names()}
    clash = sorted(set(lane.arms) & taken)
    if clash:
        raise LaneError(f"lane {lane.name!r}: arm(s) {clash} already exist")
    metric_clash = sorted(set(lane.metrics) & set(metric_names()))
    if metric_clash:
        raise LaneError(f"lane {lane.name!r}: metric(s) {metric_clash} already exist")
    if lane.arms and lane.prompt is None:
        raise LaneError(f"lane {lane.name!r} has arms but no prompt")
    _LANES[lane.name] = lane


def unregister(name: str) -> None:
    """For tests: remove a lane."""
    _LANES.pop(name, None)


def load_installed() -> None:
    """Register the lane of every installed package that offers one (entry point group `margin_bench.lanes`). Safe to call again."""
    global _LOADED
    if _LOADED:
        return
    try:
        for entry in sorted(metadata.entry_points(group=ENTRY_POINT_GROUP), key=lambda e: e.name):  # sorted: table order does not depend on install order
            try:
                made = entry.load()()
                offered = list(made) if isinstance(made, (list, tuple)) else [made]
                for lane in offered:
                    if not isinstance(lane, Lane):
                        raise LaneError(f"must return a Lane (or a list of them), not {type(lane).__name__}")
                    register(lane)
            except Exception as error:  # noqa: BLE001  a broken lane package must not stop a LongMemEval run: say so and go on without it
                print(f"warning: lane entry point {entry.name} ({entry.value}) failed (lanes it offered before the error stay registered): {type(error).__name__}: {error}", file=sys.stderr)
    finally:
        _LOADED = True


def lanes() -> list[Lane]:
    return list(_LANES.values())


def lane_of(question: Question) -> Lane | None:
    """The lane that claims the question (None: a LongMemEval question). Two lanes claiming one question is refused: the first would silently take over the question's prompt."""
    found = [lane for lane in _LANES.values() if lane.claims(question)]
    if len(found) > 1:
        raise LaneError(f"question {question.id} is claimed by {len(found)} lanes ({', '.join(lane.name for lane in found)}): a lane's `claims` must be narrower")
    return found[0] if found else None


def claiming(questions: list[Question]) -> dict[str, int]:
    """lane name -> how many of the questions it claims (only lanes that claim one)."""
    counts = {lane.name: sum(1 for q in questions if lane.claims(q)) for lane in _LANES.values()}
    return {name: n for name, n in counts.items() if n}


def settings_of(questions: list[Question]) -> dict[str, object]:
    """What a run's settings record about the lanes that claim its questions: name, package and version, default answer limit, characters per token (it decides which prompts the fit check fails). Empty for a LongMemEval run, so its config hash is unchanged."""
    out: dict[str, object] = {}
    for lane in _LANES.values():
        if any(lane.claims(q) for q in questions):
            try:
                version = metadata.version(lane.package) if lane.package else "unknown"
            except metadata.PackageNotFoundError:
                version = "unknown"
            out[lane.name] = {"package": lane.package or "unknown", "version": version, "answer_limit": lane.max_tokens, "chars_per_token": lane.chars_per_token}
    return out


def arm_names() -> tuple[str, ...]:
    """Every single-call arm of every registered lane, in registration order."""
    return tuple(arm for lane in _LANES.values() for arm in lane.arms)


def all_arms() -> tuple[str, ...]:
    from .arms import ARMS

    return (*ARMS, *arm_names())


def labels() -> dict[str, str]:
    return {arm: label for lane in _LANES.values() for arm, label in lane.arms.items()}


def revealing() -> tuple[str, ...]:
    return tuple(word for lane in _LANES.values() for word in lane.revealing)


def metric_names() -> tuple[str, ...]:
    return tuple(name for lane in _LANES.values() for name in lane.metrics)


def metric(name: str) -> MetricFactory:
    for lane in _LANES.values():
        if name in lane.metrics:
            return lane.metrics[name]
    raise LaneError(f"unknown metric {name!r}; registered: {', '.join(metric_names()) or 'none (no lane is installed)'}")


def source_of(settings: Mapping[str, object]) -> str | None:
    for lane in _LANES.values():
        found = lane.source(settings) if lane.source else None
        if found is not None:
            return found
    return None
