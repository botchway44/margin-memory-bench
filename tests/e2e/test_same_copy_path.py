"""Margin and hybrid ask the same question from a copy at ONE path (the store writes its folder into the chat text, so a path that differs by an arm index changes the prompt by a byte)."""

from __future__ import annotations

from pathlib import Path

import pytest

from margin_bench.e2e import askphase
from margin_bench.e2e import run as runmod
from margin_bench.e2e.hybrid import Embedding

from .fake_store import FakeDense
from .fakecli_helpers import cli_log, drive, question, result, write_questions
from .test_phases import StubHybrid


def test_the_arms_of_one_feed_snapshot_to_the_same_path_and_send_identical_requests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(askphase, "Hybrid", StubHybrid)
    monkeypatch.setattr(runmod, "start_embedding", lambda _procs, _work: Embedding(dense=FakeDense({}, {}), model="fake", sha256="x", pid=None))
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--arm", "margin", "--arm", "hybrid") == 0
    targets = [str(entry["to"]) for entry in cli_log(tmp_path) if entry["command"] == "snapshot"]
    assert len(targets) == 2 and targets[0] == targets[1], targets
    work = tmp_path / "work"
    a, b = result(work, "qa", arm="margin"), result(work, "qa", arm="hybrid")
    assert a["request_hashes"] and a["request_hashes"] == b["request_hashes"]
    assert next(c for c in cli_log(tmp_path) if c["command"] == "ask")["cwd"] == [c for c in cli_log(tmp_path) if c["command"] == "ask"][1]["cwd"]
