"""Questions dropped after two failed attempts, per arm: the share, and a loud warning when two arms differ by 3 or more.

A failure caused by the system under test (a context overflow, a tool loop that never ends) must not hide behind a headline table that only holds the common questions: the share
dropped is printed beside the accuracies (T1) and in failures.md, per arm and (mode, window) cell. Cells are compared by arm inside one (mode, window); reference arms are Mode 1.
"""

from __future__ import annotations

from .. import lanes
from ..arms import is_reference
from .outcomes import Cell, Outcomes, cell

WARN_GAP = 3
ORDER = ("floor", "margin", "hybrid", "oracle", "paper-oracle")


def order() -> tuple[str, ...]:
    return (*ORDER, *lanes.arm_names())


def share(outcomes: Outcomes, key: Cell) -> str:
    """`dropped/attempted (percent)` of one cell, `-` when the cell has no attempt."""
    dropped, attempted = len(outcomes.failed.get(key, [])), outcomes.attempted_of(key)
    return f"{dropped}/{attempted} ({100 * dropped / attempted:.1f}%)" if attempted else "-"


def cells_of(outcomes: Outcomes) -> list[tuple[int, int]]:
    """Every (mode, window) that any arm has a result or a drop in (a reference arm counts as Mode 1)."""
    keys = set(outcomes.cells) | set(outcomes.failed) | set(outcomes.attempted)
    return sorted({(1 if is_reference(arm) else mode, window) for arm, mode, window in keys}, key=lambda mw: (mw[0], mw[1]))


def warnings(outcomes: Outcomes) -> list[str]:
    """One line per (mode, window) where the most-dropped arm lost WARN_GAP or more questions more than the least-dropped arm."""
    lines: list[str] = []
    for mode, window in cells_of(outcomes):
        counts = {arm: len(outcomes.failed.get(cell(arm, mode, window), [])) for arm in order() if outcomes.attempted_of(cell(arm, mode, window))}
        if len(counts) < 2:
            continue
        top, low = max(counts, key=lambda a: counts[a]), min(counts, key=lambda a: counts[a])
        if counts[top] - counts[low] >= WARN_GAP:
            lines.append(f"WARNING: mode {mode} {window // 1024}K: {top} dropped {counts[top]} question(s) and {low} dropped {counts[low]}. "
                         "A gap this size may be a failure of the system under test (for example a context overflow), not bad luck: read the records in `failed/` before trusting the accuracies.")
    return lines


def table(outcomes: Outcomes) -> list[list[str]]:
    """Rows `[arm, mode, window, share]` for every arm and cell that has an attempt."""
    rows: list[list[str]] = []
    for mode, window in cells_of(outcomes):
        for arm in order():
            key = cell(arm, mode, window)
            if outcomes.attempted_of(key) and (not is_reference(arm) or mode == 1):
                rows.append([arm, str(mode), f"{window // 1024}K", share(outcomes, key)])
    return rows


def ended_table(outcomes: Outcomes) -> list[list[str]]:
    """Rows `[arm, mode, window, ended early / answers]`: runs that stopped at the turn limit, in a loop or stalled, per cell. Empty when there are none."""
    rows: list[list[str]] = []
    for mode, window in cells_of(outcomes):
        for arm in order():
            key = cell(arm, mode, window)
            n = outcomes.ended.get(key, 0)
            if n and (not is_reference(arm) or mode == 1):
                rows.append([arm, str(mode), f"{window // 1024}K", f"{n}/{outcomes.attempted_of(key)}"])
    return rows
