"""The runner against the fake margin-cli (tests/e2e/fake_cli.py): workspace scoping of Mode 2 and the failed-question policy."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from margin_bench.e2e.results import Key, ResultStore

from .fakecli_helpers import drive, question, result, write_questions


def test_mode_2_s5_search_chats_reaches_the_session_text(tmp_path: Path) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "2", "--window", "4096", "--s5") == 0
    got = result(tmp_path / "work", "qa", mode=2)
    assert str(got["answer"]).startswith("found:"), got["answer"]
    commands = got["commands"]
    assert isinstance(commands, list)
    ask = commands[-1]
    assert "--workspace" in ask


def failing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int) -> Path:
    flag = tmp_path / "fail-count"
    flag.write_text(str(count), encoding="utf-8")
    monkeypatch.setenv("FAKE_CLI_FAIL_FILE", str(flag))
    return flag


def test_two_failed_asks_leave_a_failed_record_no_result_and_the_run_goes_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    failing(tmp_path, monkeypatch, 99)
    qs = write_questions(tmp_path, [question("bad", "FAILME where?"), question("good")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096") == 0
    work = tmp_path / "work"
    key = Key("bad", 1, 4096, "margin", False)
    assert not (work / key.relative()).exists()
    record = json.loads(ResultStore(work).failed_path(key).read_text(encoding="utf-8"))
    assert record["cli_exit_code"] == 1 and "Compute error" in record["stderr_tail"] and record["timestamp"] and len(record["attempts"]) == 2
    assert all("run_end" in attempt and '"exit": "error"' in attempt for attempt in record["attempts"])  # a failed ask records how the CLI's run ended, not only its exit code
    assert str(result(work, "good")["answer"]).startswith("found:")  # one bad question did not stop the next one


def test_a_failed_first_attempt_is_retried_once_and_the_retry_is_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    failing(tmp_path, monkeypatch, 1)
    qs = write_questions(tmp_path, [question("flaky", "FAILME where?")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096") == 0
    work = tmp_path / "work"
    got = result(work, "flaky")
    retries = got["retries"]
    assert str(got["answer"]).startswith("found:") and isinstance(retries, list) and len(retries) == 1
    assert not (work / "failed").exists()


def test_a_resume_skips_a_dropped_question_and_retry_failed_runs_it_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    flag = failing(tmp_path, monkeypatch, 99)
    qs = write_questions(tmp_path, [question("bad", "FAILME where?")])
    drive(tmp_path, qs, "--mode", "1", "--window", "4096")
    work = tmp_path / "work"
    key = Key("bad", 1, 4096, "margin", False)
    assert not ResultStore(work).done(key) and ResultStore(work).dropped(key)
    capsys.readouterr()
    flag.write_text("0", encoding="utf-8")
    drive(tmp_path, qs, "--mode", "1", "--window", "4096")
    assert "1 dropped" in capsys.readouterr().out and not (work / key.relative()).exists()
    drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--retry-failed")
    assert (work / key.relative()).is_file() and not ResultStore(work).failed_path(key).exists()


def test_the_commands_in_a_result_file_hold_no_machine_path(tmp_path: Path) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096") == 0
    commands = result(tmp_path / "work", "qa")["commands"]
    assert isinstance(commands, list)
    flat = [word for command in commands for word in command]
    assert not [w for w in flat if str(tmp_path) in w or str(Path.home()) in w], flat
    assert any(w.startswith("$WORK/feeds/") for w in flat) and any(w == "$WORK/bench-settings.json" for w in flat) and all(command[0] == "python" or command[0].startswith("python") for command in commands)
