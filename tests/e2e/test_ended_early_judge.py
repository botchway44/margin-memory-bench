"""A run that ended early without a final answer is judged with an EMPTY response; older result files are judged as before."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from margin_bench.e2e import fakeset
from margin_bench.e2e.analysis import outcomes, tables
from margin_bench.e2e.judge.precheck import precheck
from margin_bench.e2e.judge_run import judge_input, judged_text

PREAMBLE = "I don't have information about that yet, let me search"


@dataclass
class Q:
    type: str
    text: str
    answer: str


def test_an_early_stop_without_a_final_answer_is_judged_empty_and_so_wrong() -> None:
    for word in ("turn_limit", "loop", "stalled"):
        result: dict[str, object] = {"qid": "q1", "qtype": "single-session-user", "answer": PREAMBLE, "exit": word, "ended_early": True, "answer_final": False}
        assert judged_text(result) == ""
        assert judged_text({**result, "answer_final": None}) == ""  # a CLI that does not say whether the text is final: not a final answer
    given = judge_input({"qid": "q1", "qtype": "x", "answer": PREAMBLE, "ended_early": True, "answer_final": False}, {"q1": Q("x", "Where?", "attic")}, Path("f.json"))
    assert given.response == "" and precheck("single-session-user", "attic", given.response, False).decision == "no"
    assert precheck("single-session-user", "attic", PREAMBLE, True).decision == "yes"  # what the preamble would have scored as an abstention question


def test_old_result_files_and_finished_runs_are_judged_exactly_as_before() -> None:
    assert judged_text({"answer": PREAMBLE}) == PREAMBLE  # a file with neither field
    assert judged_text({"answer": PREAMBLE, "ended_early": False, "answer_final": None}) == PREAMBLE
    assert judged_text({"answer": "the attic", "ended_early": True, "answer_final": True}) == "the attic"  # cut off, but the CLI says the text is a final answer


def test_the_analysis_counts_ended_early_answers_per_cell(tmp_path: Path) -> None:
    fakeset.write(tmp_path, "floor", 1, fakeset.W16, [7])
    fakeset.write(tmp_path, "margin", 1, fakeset.W16, [1, 2])
    base = tmp_path / "results" / "bg-off" / "mode1" / str(fakeset.W16) / "margin"
    for name in ("q01", "q02"):
        file = base / f"{name}.r1.json"
        file.write_text(file.read_text(encoding="utf-8").replace("{", '{"ended_early": true,', 1), encoding="utf-8")
    got = outcomes.load(tmp_path)
    assert got.ended == {("margin", 1, fakeset.W16): 2}
    text = tables.t1(got)
    assert "Ended early" in text and "| margin | 1 | 16K | 2/" in text
