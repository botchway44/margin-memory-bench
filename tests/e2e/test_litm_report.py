"""The Lost in the Middle summary: both scoring rules side by side, the counts, and the paired comparison by question. Invented results, scored through the real scorer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from margin_bench.e2e import litm_report, score
from margin_bench.e2e.results import Key, ResultStore
from margin_bench.longctx import convert_litm as conv

from .test_litm_original import write_data
from .test_run import fake_result

WINDOW = 16384


def put(work: Path, arm: str, qid: str, answer: str, mode: int = 1, tools: int = 0, compactions: int = 0, finish: str = "", early: bool = False) -> None:
    key = Key(qid, mode, WINDOW, arm, False)
    result = fake_result(key, answer)
    result.tool_calls = [{"name": "search_chats"}] * tools
    result.compactions = [{"phase": "ask"}] * compactions
    result.finish_reason, result.ended_early = finish, early
    ResultStore(work).write(key, result)


@pytest.fixture
def scored(tmp_path: Path) -> tuple[Path, list[str], dict[str, str]]:
    """Six questions x five positions. paper-full-suffix: q0-q2 right on line 1, q3 right only on line 2, q4-q5 wrong. margin: q0, q1, q3 right, q2 wrong, q4 right at three positions, q5 wrong."""
    data = write_data(tmp_path / "d")
    out = tmp_path / "o"
    assert conv.main(["--data", str(data), "--out", str(out), "--sample", "6"]) == 0
    rows = json.loads((out / "side.json").read_text(encoding="utf-8"))["questions"]
    ids = sorted({str(r["question_id"])[:-4] for r in rows})
    answer = {str(r["question_id"]): str(r["answers"][0]) for r in rows}
    work = tmp_path / "work"
    for qid, right in answer.items():
        base, position = qid[:-4], int(qid[-2:])
        n = ids.index(base)
        paper = {0: right, 1: right, 2: right, 3: f"**Short answer:**\n{right}", 4: "nothing", 5: "nothing"}[n]
        put(work, "paper-full-suffix", qid, paper, finish="length" if (n == 5 and position == 0) else "stop")
        margin = {0: right, 1: right, 2: "nothing", 3: right, 4: right if position in (0, 4, 9) else "nothing", 5: ""}[n]
        put(work, "margin", qid, margin, tools=1 if n == 0 else 0, compactions=2 if position == 19 else 0, early=(n == 5 and position == 4))
    assert score.main(["--work", str(work), "--questions", str(out / "questions.json")]) == 0
    return work, ids, answer


def test_the_sign_test_is_exact_and_two_sided() -> None:
    assert litm_report.sign_test(0, 0) == 1.0 and litm_report.sign_test(2, 1) == 1.0 and litm_report.sign_test(1, 1) == 1.0
    assert litm_report.sign_test(0, 5) == pytest.approx(0.0625) and litm_report.sign_test(5, 0) == pytest.approx(0.0625)
    assert litm_report.sign_test(1, 5) == pytest.approx(0.21875) and litm_report.sign_test(9, 1) == pytest.approx(2 * 11 / 1024)


def test_both_rules_counts_and_tool_use_are_shown_per_arm_and_position(scored: tuple[Path, list[str], dict[str, str]], capsys: pytest.CaptureFixture[str]) -> None:
    work, _ids, _answer = scored
    cells = litm_report.collect(work)
    margin, full = cells[("margin", 1, WINDOW)], cells[("paper-full-suffix", 1, WINDOW)]
    assert len(margin.rows) == 30 and len(full.rows) == 30
    assert sum(r.paper for r in full.rows) == 15 and sum(r.whole for r in full.rows) == 20  # the second-line answers of q3 count only for the whole reply
    assert sum(r.paper for r in margin.rows) == sum(r.whole for r in margin.rows) == 5 + 5 + 5 + 3
    assert sum(r.empty for r in margin.rows) == 5 and sum(r.early for r in margin.rows) == 1 and sum(r.length for r in full.rows) == 1
    assert sum(r.tools for r in margin.rows) == 5 and sum(r.compactions for r in margin.rows) == 12
    text = litm_report.render(cells)
    assert text.startswith(litm_report.EXPLAIN) and "paper rule" in text and "whole reply" in text and "gold at 0" in text and "gold at 19" in text
    line = next(x for x in text.splitlines() if x.startswith("all positions") and "n=30" in x)
    assert "paper rule" in line and "whole reply" in line


def test_the_paired_comparison_counts_questions_not_positions(scored: tuple[Path, list[str], dict[str, str]]) -> None:
    work, _ids, _answer = scored
    cells = litm_report.collect(work)
    margin, full = cells[("margin", 1, WINDOW)], cells[("paper-full-suffix", 1, WINDOW)]
    paper = litm_report.compare(margin, full, False)
    assert (paper.wins, paper.losses, paper.ties) == (2, 1, 3) and paper.p == 1.0  # q3 and q4 better, q2 worse; five positions averaged first
    whole = litm_report.compare(margin, full, True)
    assert (whole.wins, whole.losses, whole.ties) == (1, 1, 4)  # q3 is right in the whole reply of both, so it is a tie there
    text = litm_report.render(cells)
    assert "2 questions better, 1 worse, 3 tied" in text and "1 questions better, 1 worse, 4 tied" in text and "Paired by question" in text


def test_the_main_command_prints_and_refuses_an_empty_work_folder(scored: tuple[Path, list[str], dict[str, str]], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    work, _ids, _answer = scored
    questions = tmp_path / "o" / "questions.json"
    assert litm_report.main(["--work", str(work), "--questions", str(questions)]) == 0
    assert "== margin (mode 1, 16384)" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no results found"):
        litm_report.main(["--work", str(tmp_path / "empty"), "--questions", str(questions)])


def test_a_result_without_a_verdict_is_counted_and_never_scored(tmp_path: Path) -> None:
    put(tmp_path / "w", "paper-full", "lo-q0001-p00", "x")
    cells = litm_report.collect(tmp_path / "w")
    assert cells[("paper-full", 1, WINDOW)].rows == [] and cells[("paper-full", 1, WINDOW)].unjudged == 1
