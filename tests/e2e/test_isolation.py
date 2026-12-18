"""The fed store is never written by an ask, and no arm's copy holds another arm's writes: every arm asks its own fresh copy (the fake `ask` writes an `ASKED:` line into its store)."""

from __future__ import annotations

from pathlib import Path

import pytest

from margin_bench.e2e.storehash import dir_sha256

from .fakecli_helpers import cli_log, drive, question, result, write_questions


def test_asks_write_only_into_their_own_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLI_ASKED", "1")
    qs = write_questions(tmp_path, [question("qa"), question("qb")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--arm", "margin", "--arm", "floor", "--arm", "oracle") == 0
    work = tmp_path / "work"
    asks = [entry for entry in cli_log(tmp_path) if entry["command"] == "ask"]
    assert len(asks) == 6
    assert all(entry["asked_before"] == [] for entry in asks), "an arm's copy already held an ASKED line: it was not a fresh copy of the fed store"
    for marker in sorted((work / "stores").glob("*.fed.json")):
        fed = marker.with_suffix("").with_suffix("")
        recorded = marker.read_text(encoding="utf-8")
        assert dir_sha256(fed) in recorded, f"{fed.name} changed after an ask"
        assert "ASKED:" not in "".join(p.read_text(encoding="utf-8") for p in fed.rglob("store.json"))
    got = result(work, "qa")
    assert got["fed_store_sha256"] and got["snapshot_sha256"]
