"""Every failure text that reaches a file (failed/*.json, retries) goes through redact.portable: the real CLI's stderr holds absolute paths."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from margin_bench.e2e.results import Key, ResultStore

from .fakecli_helpers import drive, question, result, write_questions

ARGS = ("--mode", "1", "--window", "4096")


def count_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variable: str, count: int) -> None:
    flag = tmp_path / variable
    flag.write_text(str(count), encoding="utf-8")
    monkeypatch.setenv(variable, str(flag))


def everything(work: Path) -> str:
    """Every file a reader of the published results sees: results, failed records, run.json and the feed markers (not the request dumps or the stores, which are raw)."""
    files = [work / "run.json", *work.joinpath("results").rglob("*.json"), *work.joinpath("failed").rglob("*.json"), *work.joinpath("stores").glob("*.fed.json")]
    return "\n".join(p.read_text(encoding="utf-8") for p in sorted(files) if p.is_file())


def test_a_dropped_ask_keeps_no_machine_path_in_its_failed_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    count_file(tmp_path, monkeypatch, "FAKE_CLI_FAIL_FILE", 99)
    assert drive(tmp_path, write_questions(tmp_path, [question("bad", "FAILME where?")]), *ARGS) == 0
    work = tmp_path / "work"
    record = json.loads(ResultStore(work).failed_path(Key("bad", 1, 4096, "margin", False)).read_text(encoding="utf-8"))
    assert "Compute error" in record["stderr_tail"] and "$WORK" in record["stderr_tail"] and "~" in record["stderr_tail"]
    text = everything(work)
    assert str(work) not in text and str(Path.home()) not in text


def test_a_failed_feed_and_a_retried_ask_keep_no_machine_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    count_file(tmp_path, monkeypatch, "FAKE_CLI_FAIL_INGEST", 99)
    qs = write_questions(tmp_path, [question("badfeed")])
    assert drive(tmp_path, qs, *ARGS) == 0
    text = everything(tmp_path / "work")
    assert "ingest failed" in text and str(tmp_path) not in text and str(Path.home()) not in text


def test_the_retries_of_a_result_that_succeeded_second_time_are_redacted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    count_file(tmp_path, monkeypatch, "FAKE_CLI_FAIL_FILE", 1)
    assert drive(tmp_path, write_questions(tmp_path, [question("flaky", "FAILME where?")]), *ARGS) == 0
    got = result(tmp_path / "work", "flaky")
    assert got["retries"] and str(tmp_path) not in json.dumps(got) and str(Path.home()) not in json.dumps(got)
