"""The failure policy: a question that fails twice is dropped for its (window, mode) cell only, never for every cell, and the report shows the share dropped per arm."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from margin_bench.e2e import fakeset, report
from margin_bench.e2e.results import Key, ResultStore

from .fakecli_helpers import commands, drive, question, result, write_questions


def fail_count(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int) -> None:
    flag = tmp_path / "fail-count"
    flag.write_text(str(count), encoding="utf-8")
    monkeypatch.setenv("FAKE_CLI_FAIL_FILE", str(flag))


def test_a_question_that_failed_twice_at_one_window_is_still_tried_at_the_next(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fail_count(tmp_path, monkeypatch, 2)  # both attempts at the first window fail, then the model works
    qs = write_questions(tmp_path, [question("qa", "FAILME where?")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--window", "8192") == 0
    work = tmp_path / "work"
    assert ResultStore(work).dropped(Key("qa", 1, 4096, "margin", False))
    assert str(result(work, "qa", window=8192)["answer"]).startswith("found:")


def test_a_resume_drops_only_the_failed_cell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    fail_count(tmp_path, monkeypatch, 2)
    qs = write_questions(tmp_path, [question("qa", "FAILME where?")])
    drive(tmp_path, qs, "--mode", "1", "--window", "4096")
    capsys.readouterr()
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--window", "8192") == 0
    out = capsys.readouterr().out
    assert "1 dropped" in out and (tmp_path / "work" / Key("qa", 1, 8192, "margin", False).relative()).is_file()


def test_a_question_dropped_mid_run_is_not_asked_by_the_later_arms_of_its_cell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Margin fails twice and is dropped; the floor arm of the same cell would now succeed (the failures are used up), so a floor result or a third `ask` means the drop was ignored."""
    fail_count(tmp_path, monkeypatch, 2)
    qs = write_questions(tmp_path, [question("qa", "FAILME where?")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--arm", "margin", "--arm", "floor") == 0
    work = tmp_path / "work"
    assert not (work / Key("qa", 1, 4096, "floor", False).relative()).exists() and not (work / "failed" / "bg-off" / "mode1" / "4096" / "floor").exists()
    assert commands(tmp_path, "ask") == 2


def put_failed(work: Path, arm: str, qid: str, mode: int = 1, window: int = 16384) -> None:
    path = work / "failed" / "bg-off" / f"mode{mode}" / str(window) / arm / f"{qid}.r1.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"qid": qid, "mode": mode, "window": window, "arm": arm}), encoding="utf-8")


def render(tmp_path: Path, drops: dict[str, int]) -> dict[str, str]:
    work = tmp_path / "work"
    fakeset.build(work)
    for arm, count in drops.items():
        for n in range(count):
            put_failed(work, arm, f"q{37 + n}")
    out = tmp_path / "out"
    assert report.main(["--work", str(work), "--out", str(out)]) == 0
    return {p.name: p.read_text(encoding="utf-8") for p in out.iterdir()}


def test_t1_and_failures_show_the_share_dropped_per_arm(tmp_path: Path) -> None:
    files = render(tmp_path, {"margin": 2})
    assert "Dropped after two failed attempts" in files["T1.md"] and "2/38 (5.3%)" in files["T1.md"] and "0/36 (0.0%)" in files["T1.md"]
    assert "2/38 (5.3%)" in files["failures.md"] and "WARNING" not in files["failures.md"]  # a gap of 2 is not yet a warning


def test_a_gap_of_three_or_more_between_two_arms_prints_a_loud_warning(tmp_path: Path) -> None:
    files = render(tmp_path, {"margin": 3})
    assert "WARNING" in files["failures.md"] and "margin" in files["failures.md"].split("WARNING", 1)[1].splitlines()[0] and "WARNING" in files["report.md"]
    assert "WARNING" not in render(tmp_path / "again", {})["failures.md"]
