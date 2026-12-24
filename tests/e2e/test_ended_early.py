"""A run that ends in turn_limit, loop or stalled is a recorded model outcome: its result is written (flagged), it is not retried and nothing is dropped. Infrastructure failures stay failures."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from margin_bench.e2e.results import Key, ResultStore

from .fakecli_helpers import commands, drive, question, result, write_questions


@pytest.mark.parametrize("word", ["turn_limit", "loop", "stalled"])
def test_an_ended_early_run_is_written_flagged_and_not_retried_or_dropped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, word: str) -> None:
    monkeypatch.setenv("FAKE_CLI_END_EARLY", word)
    qs = write_questions(tmp_path, [question("slow", "ENDEARLY where?"), question("good")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096") == 0
    got = result(tmp_path / "work", "slow")
    assert got["exit"] == word and got["ended_early"] is True and got["answer_final"] is False and got["cli_exit_code"] == 1
    assert got["answer"] == "I was still searching when I stopped"
    assert commands(tmp_path, "ask") == 2  # one ask per question: no retry
    assert not ResultStore(tmp_path / "work").failed_records()
    normal = result(tmp_path / "work", "good")
    assert normal["exit"] == "complete" and normal["ended_early"] is False and normal["answer_final"] is None  # an older CLI sends no `final`


def test_an_ended_early_run_with_no_text_is_an_empty_answer_not_a_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLI_END_EARLY", "loop")
    monkeypatch.setenv("FAKE_CLI_END_EARLY_NO_TEXT", "1")
    qs = write_questions(tmp_path, [question("slow", "ENDEARLY where?")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096") == 0
    got = result(tmp_path / "work", "slow")
    assert got["answer"] == "" and got["exit"] == "loop" and got["ended_early"] is True and got["answer_final"] is None


def test_an_error_exit_and_an_unknown_exit_word_are_still_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLI_END_EARLY", "mystery")  # not one of the three words: exit code 1 with no real answer path
    monkeypatch.setenv("FAKE_CLI_END_EARLY_NO_TEXT", "1")
    qs = write_questions(tmp_path, [question("slow", "ENDEARLY where?")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096") == 0
    assert not ResultStore(tmp_path / "work").done(Key("slow", 1, 4096, "margin", False))
    assert len(ResultStore(tmp_path / "work").failed_records()) == 1
    assert commands(tmp_path, "ask") == 2  # tried twice, then dropped


def test_the_last_run_end_decides_not_the_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLI_END_EARLY", "turn_limit")
    monkeypatch.setenv("FAKE_CLI_EARLIER_RUN_END", "complete")
    qs = write_questions(tmp_path, [question("slow", "ENDEARLY where?")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096") == 0
    got = result(tmp_path / "work", "slow")
    assert got["exit"] == "turn_limit" and got["ended_early"] is True


def test_a_note_that_cannot_be_read_never_costs_an_answer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from margin_bench.e2e import buildinfo
    from margin_bench.e2e.jsonx import ShapeError

    def broken(_path: Path) -> dict[str, object]:
        raise ShapeError("not a request dump")

    monkeypatch.setattr(buildinfo, "request_fields", broken)
    monkeypatch.setattr("margin_bench.e2e.askphase._NOTED", set())
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096") == 0
    assert result(tmp_path / "work", "qa")["answer"]
    run_json = json.loads((tmp_path / "work" / "run.json").read_text(encoding="utf-8"))
    assert "not a request dump" in run_json["notes"]["request_fields_error"]["margin"]
