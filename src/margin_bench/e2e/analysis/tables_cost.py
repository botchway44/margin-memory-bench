"""T5 (tool use), T6 (cost) and T7 (judge agreement) as markdown."""

from __future__ import annotations

from pathlib import Path

from ..judge import agreement, handlabel
from .outcomes import Outcomes, calls_of, cost_of, evidence_tool_of
from .tables import arm_order, label, md, window_label


def _is_search(name: str) -> bool:
    return "search" in name


def t5(outcomes: Outcomes) -> str:
    rows: list[list[object]] = []
    for key in sorted(outcomes.cells, key=lambda k: (arm_order().index(k[0]) if k[0] in arm_order() else 99, k[1], k[2])):
        arm, mode, window = key
        results = [o.result for o in outcomes.cells[key].values()]
        calls = [calls_of(r) for r in results]
        n = len(results)
        any_search = sum(1 for c in calls if any(_is_search(str(x.get("name", ""))) for x in c))
        searches = sum(1 for c in calls for x in c if _is_search(str(x.get("name", ""))))
        refused = sum(1 for c in calls for x in c if x.get("refused") is True)
        tools = [t for t in (evidence_tool_of(r) for r in results) if t is not None]
        found = [t for t in tools if t]
        by_tool = ", ".join(f"{t}: {found.count(t)}" for t in sorted(set(found))) or "-"
        evidence = f"{len(found)}/{len(tools)} ({by_tool})" if tools else "not measured"
        rows.append([(label(arm) if arm in arm_order() else arm), mode, window_label(window), n, f"{any_search}/{n}", f"{searches / n:.2f}", f"{sum(len(c) for c in calls) / n:.2f}", refused, evidence])
    header = ["arm", "mode", "window", "n", "questions that searched", "searches per question", "tool calls per question", "refused calls", "evidence found by a tool"]
    note = ("The last column counts the questions where a tool result held evidence text (`evidence_tool` in the result file, by tool name), out of the questions measured; "
            "the rest were answered from the window or the evidence was not found. Definition and limits: margin_bench/e2e/evidence.py.\n")
    return "## T5. Tool use\n\nA search is any call whose tool name contains `search` (`search_chats`, `notebook_search`).\n\n" + (md(header, rows) if rows else "No results yet.\n") + "\n" + note


def t6(outcomes: Outcomes) -> str:
    rows: list[list[object]] = []
    for key in sorted(outcomes.cells, key=lambda k: (arm_order().index(k[0]) if k[0] in arm_order() else 99, k[1], k[2])):
        arm, mode, window = key
        results = [o.result for o in outcomes.cells[key].values()]
        n = len(results)
        feed = sum(cost_of(r)["feed"] for r in results) / n / 60_000
        ask = sum(cost_of(r)["ask"] for r in results) / n / 60_000
        compactions = sum(len(c) for r in results if isinstance(c := r.get("compactions"), list))
        failed = sum(v for r in results if isinstance(v := r.get("compaction_failed"), int))
        flagged = sum(1 for r in results if r.get("cli_exit_code") == 5)
        rows.append([(label(arm) if arm in arm_order() else arm), mode, window_label(window), n, f"{feed:.2f}", f"{ask:.2f}", f"{compactions / n:.1f}", failed, flagged])
    unjudged = sum(len(v) for v in outcomes.unjudged.values())
    tail = f"\n{unjudged} result file(s) have no judge verdict yet and are left out of every table.\n" if unjudged else ""
    return "## T6. Cost\n\nMean minutes per question per stage; compactions per question; summary failures (a failed compaction, CLI exit 5).\n\n" + (
        md(["arm", "mode", "window", "n", "feed min", "ask min", "compactions", "failed summaries", "runs with exit 5"], rows) if rows else "No results yet.\n") + tail


def t7(outcomes: Outcomes, hand: Path | None) -> str:
    out = ["## T7. Judge\n"]
    judged = sum(len(v) for v in outcomes.cells.values())
    out.append(f"{judged} judged answer(s) are in the tables.\n")
    if hand is None:
        return "\n".join(out) + "\nNo hand labels given (`--hand-labels <folder>` with sample-key.json and labels.csv): agreement not computed.\n"
    key = handlabel.read_key(hand / "sample-key.json")
    labels = handlabel.read_labels(hand / "labels.csv", sorted(key))
    return "\n".join(out) + "\n" + agreement.render(labels, key)
