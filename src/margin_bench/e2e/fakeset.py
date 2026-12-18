"""A fixed fake result set for the analysis tests: 36 questions, 6 per type, every cell worked out by hand (C-434, slice S3). Writes S1's result files and the judge's verdicts.

Questions q01..q36, type = TYPES[(i - 1) // 6]. Correct sets (the questions an arm got right):

    floor 16K  q07-q12                          Margin 16K   q01-q12                 (6 only Margin)
    floor 32K  q07-q12, q19                     Margin 32K   q07-q12, q19, q13-q18, q20-q25    (12 only Margin)      Mode 2 32K  Margin 32K - q13-q15 + q26-q28
    floor 64K  q07-q12                          Margin 64K   q07-q17                 (5 only Margin)                   hybrid 64K  Margin 64K + q01-q06
    oracle 64K q07-q30                          paper-oracle 64K  q01-q36 (all)
Floor and oracle are Mode 1 files. Margin is also given in Mode 2 at 32K only.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from pathlib import Path

TYPES = ("knowledge-update", "multi-session", "single-session-assistant", "single-session-preference", "single-session-user", "temporal-reasoning")
W16, W32, W64 = 16384, 32768, 65536


def qid(i: int) -> str:
    return f"q{i:02d}"


def qtype(i: int) -> str:
    return TYPES[(i - 1) // 6]


def span(*ranges: tuple[int, int]) -> set[int]:
    return {i for lo, hi in ranges for i in range(lo, hi + 1)}


FLOOR = {W16: span((7, 12)), W32: span((7, 12), (19, 19)), W64: span((7, 12))}
MARGIN = {W16: span((1, 12)), W32: span((7, 12), (19, 19), (13, 18), (20, 25)), W64: span((7, 17))}
MODE2_32 = (MARGIN[W32] - span((13, 15))) | span((26, 28))
HYBRID64 = MARGIN[W64] | span((1, 6))
ORACLE64 = span((7, 30))
PAPER64 = span((1, 36))
SECONDARY = frozenset(qid(i) for i in span((1, 10)))


def write(work: Path, arm: str, mode: int, window: int, correct: Iterable[int], judged: bool = True, extra: dict[str, object] | None = None,
          per_question: Callable[[int], dict[str, object]] | None = None) -> None:
    """One result file and one verdict file per question of the 36, `correct` marking the right ones."""
    right = set(correct)
    for i in range(1, 37):
        rel = Path(f"bg-off/mode{mode}/{window}/{arm}/{qid(i)}.r1.json")
        result: dict[str, object] = {
            "schema": 1, "qid": qid(i), "qtype": qtype(i), "abstention": False, "mode": mode, "window": window, "arm": arm, "repeat": 1, "answer": f"answer {i}",
            "exit": "complete", "cli_exit_code": 0, "tool_calls": [], "compactions": [], "compaction_failed": 0, "ms": {"feed": 60_000, "ask": 30_000}, **(extra or {}), **(per_question(i) if per_question else {}),
        }
        (work / "results" / rel).parent.mkdir(parents=True, exist_ok=True)
        (work / "results" / rel).write_text(json.dumps(result), encoding="utf-8")
        if judged:
            verdict = {"question_id": qid(i), "question_type": qtype(i), "abstention": False, "path": "model", "official": i in right, "strict": i in right}
            (work / "judged" / rel).parent.mkdir(parents=True, exist_ok=True)
            (work / "judged" / rel).write_text(json.dumps(verdict), encoding="utf-8")


def live_at(i: int, mode: int, window: int) -> bool:
    """S3b `evidence_live_at_question` of the margin cells. Mode 1: q01-q18 have their evidence in the OLDEST session and q19-q36 in the NEWEST, a haystack of 17,298
    estimated tokens, so at 16K the oldest is folded away (live = q19-q36) and at 32K and 64K nothing is folded. Mode 2: the question chat starts empty, never live."""
    return mode == 1 and (window >= W32 or i >= 19)


def margin_fields(mode: int, window: int) -> Callable[[int], dict[str, object]]:
    """Margin cells: the evidence field and `evidence_tool` = search_chats for the odd questions (a tool surfaced it), "" for the even ones."""
    return lambda i: {"evidence_live_at_question": live_at(i, mode, window), "evidence_tool": "search_chats" if i % 2 else ""}


def build(work: Path) -> None:
    for w in (W16, W32, W64):
        write(work, "floor", 1, w, FLOOR[w], extra={"evidence_tool": ""})
        write(work, "margin", 1, w, MARGIN[w], per_question=margin_fields(1, w), extra={"tool_calls": [{"name": "search_chats", "args": "{}", "chars": 10, "isError": False, "refused": False}]})
    write(work, "margin", 2, W32, MODE2_32, per_question=margin_fields(2, W32))
    write(work, "hybrid", 1, W64, HYBRID64)
    write(work, "oracle", 1, W64, ORACLE64, extra={"evidence_tool": ""})
    write(work, "paper-oracle", 1, W64, PAPER64)  # outside Margin: no dumps, so both fields are absent (an older-style file)
