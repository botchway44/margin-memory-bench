"""`--order reverse` reverses the arms as well as the questions, and the arm order is recorded and compared between repeats."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from margin_bench.e2e import compare_repeats

from .fakecli_helpers import drive, question, write_questions
from .test_compare_repeats import put

ARGS = ("--mode", "1", "--window", "4096", "--arm", "margin", "--arm", "floor")


def arms_run(tmp_path: Path, order: str, work: str) -> list[str]:
    qs = write_questions(tmp_path, [question("qa"), question("qb")])
    assert drive(tmp_path, qs, *ARGS, "--order", order, work=work) == 0
    return json.loads((tmp_path / work / "run.json").read_text(encoding="utf-8"))["arm_order"]


def test_forward_runs_margin_then_floor_and_reverse_floor_then_margin(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert arms_run(tmp_path, "forward", "a") == ["margin", "floor"]
    forward = capsys.readouterr().out
    assert arms_run(tmp_path, "reverse", "b") == ["floor", "margin"]
    reverse = capsys.readouterr().out
    assert forward.index(" margin: exit") < forward.index(" floor: exit")
    assert reverse.index(" floor: exit") < reverse.index(" margin: exit")
    assert reverse.index("qb mode 1 window 4096 floor") < reverse.index("qa mode 1 window 4096 floor")  # the questions are reversed too


def test_compare_repeats_reports_different_arm_orders(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    put(a, "q1", "x", ["h"], True, "forward")
    put(b, "q1", "x", ["h"], True, "reverse")
    for work, order in ((a, ["margin", "floor"]), (b, ["floor", "margin"])):
        document = json.loads((work / "run.json").read_text(encoding="utf-8"))
        (work / "run.json").write_text(json.dumps({**document, "arm_order": order}), encoding="utf-8")
    assert compare_repeats.compare(a, b).arm_order_a == ["margin", "floor"]
    compare_repeats.main(["-a", str(a), "-b", str(b)])
    assert "arm order: A margin, floor; B floor, margin (different arm orders)" in capsys.readouterr().out
