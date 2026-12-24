"""Shared helpers for the tests that drive run.main with the fake margin-cli (tests/e2e/fake_cli.py): no node, no model."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from margin_bench.e2e import run
from margin_bench.e2e.results import Key, ResultStore
from margin_bench.e2e.testing import write_script

FAKE_CLI = Path(__file__).resolve().parent / "fake_cli.py"


def question(qid: str, text: str = "Where is the thing?", needle_session: int = 0, sessions: int = 3) -> dict[str, object]:
    ids = [f"{qid}s{n}" for n in range(sessions)]
    dates = [f"2024/01/0{n + 1} (Mon) 09:00" for n in range(sessions)]
    chats = [[{"role": "user", "content": ("the needle is in the attic" if n == needle_session else f"plain talk {n}"), "has_answer": n == needle_session},
              {"role": "assistant", "content": "ok"}] for n in range(sessions)]
    return {"question_id": qid, "question_type": "single-session-user", "question": text, "question_date": "2024/02/01 (Thu) 10:00", "answer": "attic",
            "haystack_session_ids": ids, "haystack_dates": dates, "answer_session_ids": [ids[needle_session]], "haystack_sessions": chats}


def write_questions(folder: Path, raws: list[dict[str, object]]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "questions.json"
    path.write_text(json.dumps(raws), encoding="utf-8")
    return path


def drive(tmp: Path, questions: Path, *extra: str, work: str = "work", strict_path: bool = False) -> int:
    """Run the adapter against the fake CLI. The pytest folder carries the test's name (which may hold 'hybrid' or 'floor'), so the revealing-path guard is switched off
    unless `strict_path` (the tests of that guard) is set."""
    os.environ["FAKE_CLI_REGISTRY"] = str(tmp / "registry")
    os.environ["FAKE_CLI_LOG"] = str(tmp / "cli.log")
    script = write_script(tmp)
    return run.main(["--cli", str(FAKE_CLI), "--node", sys.executable, "--work", str(tmp / work), "--questions", str(questions), "--servers", "fake",
                     "--script", str(script), *([] if strict_path else ["--allow-revealing-path"]), *extra])


def result(work: Path, qid: str, mode: int = 1, window: int = 4096, arm: str = "margin") -> dict[str, object]:
    return ResultStore(work).read(Key(qid, mode, window, arm, False))


def cli_log(tmp: Path) -> list[dict[str, object]]:
    """Every command the fake margin-cli ran, in order (`command` and `store`)."""
    path = tmp / "cli.log"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []


def commands(tmp: Path, name: str) -> int:
    return sum(1 for entry in cli_log(tmp) if entry["command"] == name)


def pretend_built_margin(monkeypatch: pytest.MonkeyPatch, tmp: Path) -> None:
    """For the tests that start a REAL-servers run with a made-up `--cli`: a real run insists on the checkout layout and a readable turn limit, which these tests are not about."""
    from margin_bench.e2e import buildinfo

    monkeypatch.setattr(buildinfo, "check_layout", lambda _cli: tmp)
    real = buildinfo.cli_build
    monkeypatch.setattr(buildinfo, "cli_build", lambda cli, node="node", runner=buildinfo.run_text: {**real(cli, node, runner), "max_turns": 50})
