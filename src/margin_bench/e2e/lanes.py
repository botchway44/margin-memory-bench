"""Lanes: benchmarks that live in another package and run through this shared runner.

The runner knows LongMemEval. A lane (Lost in the Middle, RULER, NoLiMa, ...) is a package that converts its data into the LongMemEval file shape and plugs four things into the runner,
through ONE `Lane` value, without the runner naming the lane anywhere:

    arms       single-call arms (the prompt goes to the chat server as one message, no store, no tools; like `paper-oracle`): name -> the label used in the tables
    prompt     the exact prompt of one of those arms for one question of the lane (`claims` says which questions are the lane's)
    metrics    scorers for `python -m margin_bench.e2e.score --metric <name>`
    revealing  words a --work path must not hold (the chat model sees the fed store's path); words of 3 characters or fewer match whole tokens only (`vt`, not `devtools`)
    source     the dataset label of a converted file (read from its side.json `settings`)

Everything else a lane needs (the paper-style fit check, once-per-question rules, a control sample, preflight refusals) is an optional field with a default that does nothing.
A package offers its lane through the entry point group `margin_bench.lanes`: an entry whose target is a function that returns a `Lane` (or a list of them: one package may hold several lanes). `load_installed()` registers every installed one;
`register()` takes a `Lane` directly (the tests use it). Nothing is loaded unless something calls one of these, so the runner alone behaves exactly as before.
"""

from __future__ import annotations

import argparse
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
    revealing: tuple[str, ...] = ()  # words of 3 characters or fewer match only as whole tokens
    describe: str = ""  # how a result file's notes name the lane's prompt ("the Lost in the Middle paper's QA prompt"); default: "the <name> lane's single-call prompt"
    source: Callable[[Mapping[str, object]], str | None] | None = None  # (side.json `settings`) -> the dataset label, or None when the file is not this lane's


_LANES: dict[str, Lane] = {}
_LOADED = False


class LaneError(ValueError):
    """A lane clashes with a built-in or an earlier lane."""


def register(lane: Lane) -> None:
    """Add a lane. Registering the same value twice is a no-op; a second lane with the same name, an arm that is taken, or a metric that is taken is refused."""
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
    for entry in metadata.entry_points(group=ENTRY_POINT_GROUP):
        made = entry.load()()
        offered = list(made) if isinstance(made, (list, tuple)) else [made]
        for lane in offered:
            if not isinstance(lane, Lane):
                raise LaneError(f"entry point {entry.name}: {entry.value} must return a Lane (or a list of them), not {type(lane).__name__}")
            register(lane)
    _LOADED = True


def lanes() -> list[Lane]:
    return list(_LANES.values())


def lane_of(question: Question) -> Lane | None:
    return next((lane for lane in _LANES.values() if lane.claims(question)), None)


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
