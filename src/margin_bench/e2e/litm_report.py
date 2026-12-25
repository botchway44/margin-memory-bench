"""`python -m margin_bench.e2e.litm_report --work <work folder> --questions <converted questions.json>`: the Lost in the Middle results of a work folder, per arm and per gold position.

Two scores are ALWAYS shown side by side, because the choice between them changes the picture:

    paper rule   the answer is on the FIRST line of the reply (what the paper's evaluation scores, so a reply cannot pass by copying the context)
    whole reply  the answer is anywhere in the reply (a diagnostic: it shows how much of the gap is the reply's layout, for instance a `**Short answer:**` line before the answer)

Per row: n, both scores, how many replies were empty, stopped on the answer limit (`finish_reason` length) or ended early (turn limit, loop, stall), and for the Margin arms the tool calls and
compactions. Then the paired comparison of every Margin cell with `paper-full-suffix` (the same documents, asked the same way) BY QUESTION: the five positions of a question are not independent, so
each question's positions are averaged first, a question counts as a win, a loss or a tie, and the exact two-sided sign test is run on the questions that are not tied.

Reads `<work>/results` and `<work>/judged` (run `margin_bench.e2e.score` first); repeat 1 only. Starts nothing.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .jsonx import as_dict, get_int, get_str

EXPLAIN = ("paper rule = the answer is on the FIRST line of the reply (what the paper scores); whole reply = the answer is anywhere in the reply (a diagnostic). "
           "Both are shown for every row.")
BASE = "paper-full-suffix"
_NAME = re.compile(r"^(?P<qid>.+)\.r1\.json$")
_POSITION = re.compile(r"-p(\d\d)$")


@dataclass
class Row:
    qid: str
    position: str
    paper: bool
    whole: bool
    empty: bool
    length: bool
    early: bool
    tools: int
    compactions: int


@dataclass
class Cell:
    arm: str
    mode: int
    window: int
    rows: list[Row] = field(default_factory=list)
    unjudged: int = 0

    @property
    def label(self) -> str:
        return self.arm if self.arm.startswith("paper-") else f"{self.arm} (mode {self.mode}, {self.window})"


def position_of(qid: str) -> str:
    found = _POSITION.search(qid)
    return str(int(found.group(1))) if found else "-"


def collect(work: Path) -> dict[tuple[str, int, int], Cell]:
    cells: dict[tuple[str, int, int], Cell] = {}
    base = work / "results"
    for path in sorted(base.rglob("*.json")) if base.is_dir() else []:
        named = _NAME.match(path.name)
        if named is None or path.name.startswith("."):
            continue
        mode, window, arm = int(path.parents[2].name.removeprefix("mode")), int(path.parents[1].name), path.parent.name
        cell = cells.setdefault((arm, mode, window), Cell(arm, mode, window))
        result = as_dict(json.loads(path.read_text(encoding="utf-8")), str(path))
        verdict_path = work / "judged" / path.relative_to(base)
        if not verdict_path.is_file():
            cell.unjudged += 1
            continue
        verdict = as_dict(json.loads(verdict_path.read_text(encoding="utf-8")), str(verdict_path))
        if get_str(verdict, "path") == "error":
            cell.unjudged += 1
            continue
        paper = verdict.get("official") is True
        whole = verdict.get("any_line")
        calls, compactions = result.get("tool_calls"), result.get("compactions")
        qid = named.group("qid")
        cell.rows.append(Row(qid, position_of(qid), paper, whole is True if isinstance(whole, bool) else paper, not get_str(result, "answer").strip(), get_str(result, "finish_reason") == "length",
                             result.get("ended_early") is True, len(calls) if isinstance(calls, list) else 0, len(compactions) if isinstance(compactions, list) else get_int(result, "compactions")))
    return cells


def base_question(qid: str) -> str:
    return _POSITION.sub("", qid)


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided sign test on the questions that are not tied (p = 0.5 under no difference); 1.0 when nothing is left."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n
    return min(1.0, 2 * tail)


@dataclass(frozen=True)
class Paired:
    wins: int
    losses: int
    ties: int
    p: float

    def line(self, label: str) -> str:
        return f"{label}: {self.wins} questions better, {self.losses} worse, {self.ties} tied; exact sign test p = {self.p:.4f}"


def per_question(rows: list[Row], whole: bool) -> dict[str, float]:
    grouped: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        grouped[base_question(r.qid)].append(r.whole if whole else r.paper)
    return {q: sum(v) / len(v) for q, v in grouped.items()}


def compare(a: Cell, b: Cell, whole: bool) -> Paired:
    """Cell `a` against `b` on the questions both have: five positions averaged per question first."""
    left, right = per_question(a.rows, whole), per_question(b.rows, whole)
    wins = sum(1 for q in left if q in right and left[q] > right[q])
    losses = sum(1 for q in left if q in right and left[q] < right[q])
    ties = sum(1 for q in left if q in right and left[q] == right[q])
    return Paired(wins, losses, ties, sign_test(wins, losses))


def pct(hits: int, n: int) -> str:
    return f"{hits}/{n} ({100 * hits / n:.0f}%)" if n else "-"


def table_line(label: str, rows: list[Row], unjudged: int = 0) -> str:
    n = len(rows)
    tools, compactions = sum(r.tools for r in rows), sum(r.compactions for r in rows)
    return (f"{label:<34} n={n:<4} paper rule {pct(sum(r.paper for r in rows), n):<12} whole reply {pct(sum(r.whole for r in rows), n):<12} empty {sum(r.empty for r in rows):<3} length {sum(r.length for r in rows):<3} "
            f"ended early {sum(r.early for r in rows):<3} tool calls {tools:<4} compactions {compactions}" + (f"  (+{unjudged} without a verdict)" if unjudged else ""))


def render(cells: dict[tuple[str, int, int], Cell]) -> str:
    out = [EXPLAIN, ""]
    for key in sorted(cells):
        cell = cells[key]
        out.append(f"== {cell.label}")
        out.append(table_line("all positions", cell.rows, cell.unjudged))
        for position in sorted({r.position for r in cell.rows}, key=lambda p: (p == "-", int(p) if p != "-" else 0)):
            out.append(table_line(f"  gold at {position}" if position != "-" else "  (no position)", [r for r in cell.rows if r.position == position]))
        out.append("")
    base = [c for c in cells.values() if c.arm == BASE]
    margins = [c for c in cells.values() if not c.arm.startswith("paper-") and c.arm not in ("floor", "oracle")]
    if base and margins:
        out.append(f"== Paired by question: each Margin cell against {BASE} (the five positions of a question are averaged first; the questions are the unit)")
        for m in sorted(margins, key=lambda c: (c.arm, c.mode, c.window)):
            out.append("  " + compare(m, base[0], False).line(f"{m.label}, paper rule"))
            out.append("  " + compare(m, base[0], True).line(f"{m.label}, whole reply"))
    elif margins:
        out.append(f"(no {BASE} results: the paired comparison needs that arm)")
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="margin_bench.e2e.litm_report", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--questions", type=Path, required=True, help="the converted questions.json (kept for symmetry with score; the scores come from judged/)")
    args = p.parse_args(argv)
    if not args.questions.is_file():
        raise SystemExit(f"{args.questions}: not found")
    cells = collect(args.work)
    if not cells:
        raise SystemExit(f"{args.work}: no results found (run the arms, then margin_bench.e2e.score)")
    print(render(cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
