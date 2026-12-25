"""T1 to T4 of the plan (section 6) as markdown, generated from the outcomes. Every arm is shown, including the ones that lose."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ..arms import REFERENCE_ARMS
from . import drops
from .outcomes import ORACLE_WINDOW, Outcome, Outcomes, cell, live_of
from .stats import MIN_GAP, Interval, bootstrap, recovery, recovery_gap, recovery_point

LABELS = {"margin": "Margin-FTS5", "hybrid": "Margin-hybrid", "floor": "floor (no memory)", "oracle": "oracle (Margin, evidence only)", "paper-oracle": "oracle (paper prompt, dated; outside Margin)", "paper-closedbook": "closed book (paper prompt; outside Margin)", "paper-full": "all documents (paper prompt; outside Margin)", "paper-closedbook-suffix": "closed book (paper prompt + suffix; outside Margin)", "paper-full-suffix": "all documents (paper prompt + suffix; outside Margin)"}
GAP_HEAD = "gap (oracle - floor, questions)"
ARM_ORDER = ("floor", "margin", "hybrid", "oracle", "paper-oracle", "paper-closedbook", "paper-full", "paper-closedbook-suffix", "paper-full-suffix")


def md(header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out) + "\n"


def frac(outcomes: dict[str, Outcome]) -> str:
    if not outcomes:
        return "-"
    k = sum(o.correct for o in outcomes.values())
    return f"{100 * k / len(outcomes):.1f}% ({k}/{len(outcomes)})"


def window_label(window: int) -> str:
    return f"{window // 1024}K"


def modes_present(outcomes: Outcomes) -> list[int]:
    return sorted({k[1] for k in outcomes.cells if k[0] not in REFERENCE_ARMS})


def windows_present(outcomes: Outcomes) -> list[int]:
    return sorted({k[2] for k in outcomes.cells if k[0] == "margin" or k[0] == "hybrid"} | {k[2] for k in outcomes.cells if k[0] == "floor"})


def t1(outcomes: Outcomes) -> str:
    out = ["## T1. Accuracy by arm and window\n", "Each cell: accuracy (correct/n). n counts the judged questions of that cell. The oracle rows are the reference points (the oracle runs at 64K only).\n"]
    for mode in modes_present(outcomes) or [1]:
        windows = windows_present(outcomes)
        rows: list[list[object]] = []
        for arm in ARM_ORDER:
            cells = [frac(outcomes.get(cell(arm, mode, w))) for w in windows]
            extra = [w for w in sorted({k[2] for k in outcomes.cells if k[0] == arm}) if w not in windows]
            if all(c == "-" for c in cells) and not extra:
                continue
            rows.append([LABELS[arm], *cells, ", ".join(f"{window_label(w)}: {frac(outcomes.get(cell(arm, mode, w)))}" for w in extra) or "-"])
        out.append(f"### Mode {mode}\n\n" + md(["arm", *(window_label(w) for w in windows), "other windows"], rows))
    out.append(dropped_block(outcomes))
    return "\n".join(out)


def dropped_block(outcomes: Outcomes) -> str:
    """The share of questions each arm lost to two failed attempts, beside the accuracies: a failure of the system under test must not be hidden by the common-question rule."""
    rows = drops.table(outcomes)
    text = "### Dropped after two failed attempts (share of the questions attempted)\n\n" + (md(["arm", "mode", "window", "dropped"], rows) if rows else "None.\n")
    ended = drops.ended_table(outcomes)
    early = "### Ended early (turn limit, loop or stall; written as answers, judged with an empty response, never dropped)\n\n" + (md(["arm", "mode", "window", "ended early / attempted"], ended) if ended else "None.\n")
    return "\n".join([*(f"**{w}**\n" for w in drops.warnings(outcomes)), text, early])


@dataclass(frozen=True)
class Triple:
    qids: tuple[str, ...]
    arm: tuple[bool, ...]
    floor: tuple[bool, ...]
    oracle: tuple[bool, ...]


def triple(outcomes: Outcomes, arm: str, mode: int, window: int, oracle_window: int = ORACLE_WINDOW, only: Callable[[str], bool] | None = None) -> Triple:
    a, f, o = outcomes.get(cell(arm, mode, window)), outcomes.get(cell("floor", 1, window)), outcomes.get(cell("oracle", 1, oracle_window))
    ids = sorted(q for q in a.keys() & f.keys() & o.keys() if only is None or only(q))
    return Triple(tuple(ids), tuple(a[q].correct for q in ids), tuple(f[q].correct for q in ids), tuple(o[q].correct for q in ids))


def recovery_cells(t: Triple, min_gap: int = MIN_GAP) -> tuple[str, str]:
    gap = recovery_gap(t.floor, t.oracle)
    if 0 < gap < min_gap:
        return "too small to say", "-"
    point = recovery_point(t.arm, t.floor, t.oracle, min_gap)
    if point is None:
        return "undefined (oracle does not beat floor)", "-"
    interval: Interval | None = bootstrap(len(t.qids), recovery(t.arm, t.floor, t.oracle))
    span = f"[{interval.low:.2f}, {interval.high:.2f}]" if interval and interval.usable else "undefined in >5% of resamples"
    return f"{point:.2f}", span


def _acc(values: Sequence[bool]) -> str:
    return f"{100 * sum(values) / len(values):.1f}%" if values else "-"


def t2(outcomes: Outcomes, oracle_window: int = ORACLE_WINDOW, min_gap: int = MIN_GAP) -> str:
    rows: list[list[object]] = []
    for mode in modes_present(outcomes):
        for arm in ("margin", "hybrid"):
            for w in sorted({k[2] for k in outcomes.cells if k[0] == arm and k[1] == mode}):
                t = triple(outcomes, arm, mode, w, oracle_window)
                if not t.qids:
                    continue
                point, span = recovery_cells(t, min_gap)
                rows.append([mode, LABELS[arm], window_label(w), len(t.qids), _acc(t.floor), _acc(t.arm), _acc(t.oracle), point, span, recovery_gap(t.floor, t.oracle)])
    head = ["## T2. Recovery = (Margin - floor) / (oracle - floor)\n",
            (f"Recovery needs a gap (oracle minus floor) of at least {min_gap} questions; below that the cell says 'too small to say'. Oracle = Margin fed only the evidence sessions, at {window_label(oracle_window)}. Floor = the window alone, at the same window as the arm. Questions in all three cells only; "
             "95% bootstrap interval, 10,000 resamples, seed 20261217.\n")]
    return "\n".join(head) + "\n" + (md(["mode", "arm", "window", "n", "floor", "arm acc", "oracle", "recovery", "95% interval", GAP_HEAD], rows) if rows else "No cell has floor, Margin and oracle results yet.\n")


def _by_type(d: dict[str, Outcome], asked: dict[str, Outcome], qtype: str) -> str:
    """correct/n of the questions of one type that `d` answered and the Margin cell `asked` also did."""
    sub = [x for q, x in d.items() if x.qtype == qtype and q in asked]
    return f"{sum(x.correct for x in sub)}/{len(sub)}" if sub else "-"


def t3(outcomes: Outcomes, oracle_window: int = ORACLE_WINDOW) -> str:
    out = ["## T3. Accuracy per question type (correct/n)\n"]
    shown = False
    for (arm, mode, w) in sorted(k for k in outcomes.cells if k[0] == "margin"):
        a, f, o = outcomes.get((arm, mode, w)), outcomes.get(cell("floor", 1, w)), outcomes.get(cell("oracle", 1, oracle_window))
        types = sorted({x.qtype for x in a.values()})
        rows = [[name, _by_type(f, a, name), _by_type(a, a, name), _by_type(o, a, name)] for name in types]
        out.append(f"### Mode {mode}, {window_label(w)}\n\n" + md(["type", "floor", "Margin-FTS5", f"oracle ({window_label(oracle_window)})"], rows))
        shown = True
    return "\n".join(out) if shown else out[0] + "\nNo Margin results yet.\n"


class _Is:
    """A filter on question ids: the live map says `want` (True, False or None) for the id."""

    def __init__(self, live: dict[str, bool | None], want: bool | None) -> None:
        self.live, self.want = live, want

    def __call__(self, qid: str) -> bool:
        return self.live.get(qid) is self.want


def t4(outcomes: Outcomes, oracle_window: int = ORACLE_WINDOW, min_gap: int = MIN_GAP) -> str:
    out = ["## T4. Evidence still in the window at the question (live) vs folded away\n",
           ("Live = at least one evidence turn (the dataset's `has_answer`) was inside the model's first request of the question, as a user or assistant message, "
            "after every compaction (`evidence_live_at_question` in the result file, measured from the request dumps; definition in margin_bench/e2e/evidence.py): the share the window "
            "earns, not the memory. Folded = none was. 'Not measured' = the result carries no value (an older result file, no evidence flag, no dump).\n")]
    rows: list[list[object]] = []
    for mode in modes_present(outcomes):
        for w in sorted({k[2] for k in outcomes.cells if k[0] == "margin" and k[1] == mode}):
            live = {q: live_of(o.result) for q, o in outcomes.get(cell("margin", mode, w)).items()}
            for name, want in (("live", True), ("folded", False), ("not measured", None)):
                t = triple(outcomes, "margin", mode, w, oracle_window, only=_Is(live, want))
                if not t.qids:
                    continue
                point, span = recovery_cells(t, min_gap)
                rows.append([mode, window_label(w), name, len(t.qids), _acc(t.floor), _acc(t.arm), _acc(t.oracle), point, span, recovery_gap(t.floor, t.oracle)])
    return "\n".join(out) + "\n" + (md(["mode", "window", "evidence", "n", "floor", "Margin-FTS5", "oracle", "recovery", "95% interval", GAP_HEAD], rows) if rows else "No cell has floor, Margin and oracle results yet.\n")
