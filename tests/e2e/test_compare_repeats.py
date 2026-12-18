"""The repeat comparer: answer equality, request-hash equality, flip rate and the question order, over two small fake work folders."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from margin_bench.e2e import compare_repeats


def put(work: Path, qid: str, answer: str, hashes: list[str], official: bool | None, order: str | None = None) -> None:
    rel = Path("bg-off/mode1/4096/margin") / f"{qid}.r1.json"
    (work / "results" / rel).parent.mkdir(parents=True, exist_ok=True)
    (work / "results" / rel).write_text(json.dumps({"qid": qid, "answer": answer, "request_hashes": hashes}), encoding="utf-8")
    if official is not None:
        (work / "judged" / rel).parent.mkdir(parents=True, exist_ok=True)
        (work / "judged" / rel).write_text(json.dumps({"path": "model", "official": official}), encoding="utf-8")
    if order is not None:
        (work / "run.json").write_text(json.dumps({"config": {"order": order}}), encoding="utf-8")


def test_counts_equal_the_hand_worked_numbers(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    put(a, "q1", "x", ["h1"], True, "forward")
    put(a, "q2", "y", ["h2"], True)
    put(a, "q3", "z", ["h3"], False)
    put(a, "q4", "only a", [], None)
    put(b, "q1", "x", ["h1"], True, "reverse")
    put(b, "q2", "y changed", ["h2"], False)  # answer differs, hashes equal, verdict flipped
    put(b, "q3", "z", ["other"], False)  # answer equal, hashes differ, no flip
    put(b, "q5", "only b", [], None)
    got = compare_repeats.compare(a, b)
    assert (got.both, got.answer_equal, got.hashes_equal, got.judged_both, got.flips) == (3, 2, 2, 3, 1)
    assert got.flip_rate == pytest.approx(1 / 3) and got.only_a == ["bg-off/mode1/4096/margin/q4.r1.json"] and (got.order_a, got.order_b) == ("forward", "reverse")
    assert compare_repeats.main(["-a", str(a), "-b", str(b)]) == 0
    out = capsys.readouterr().out
    assert "answers equal: 2/3" in out and "request hashes equal: 2/3" in out and "flip rate: 1/3 = 33.3%" in out and "(different orders)" in out


def test_the_same_order_is_called_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tmp_path / "a", "q1", "x", ["h"], True, "forward")
    put(tmp_path / "b", "q1", "x", ["h"], True, "forward")
    compare_repeats.main(["-a", str(tmp_path / "a"), "-b", str(tmp_path / "b")])
    assert "SAME order" in capsys.readouterr().out
