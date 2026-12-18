"""The runner against the fake margin-cli (tests/e2e/fake_cli.py): workspace scoping of Mode 2 and the failed-question policy."""

from __future__ import annotations

from pathlib import Path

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
