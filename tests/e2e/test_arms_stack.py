"""Floor and oracle through a REAL margin-cli and a real throwaway store against scripted model servers (C-434, slice S3). Gated like test_stack.py:

    MARGIN_REPO=<margin checkout> LME_E2E_STACK=1 MARGIN_CLI=<margin checkout>/ui/apps/margin-cli/dist/bin.js PATH=/opt/homebrew/opt/node@24/bin:$PATH uv run pytest -q tests/e2e/test_arms_stack.py

Haystack: compact_raw(31), 31 sessions of one 558-token pair = 17,298 estimated tokens, question "What is the first note?" asked at window 16384.
  floor: budget min(0.6 x 16384 = 9830, 0.7 x 16384 - 3000 = 8468) = 8468 -> 15 pairs (8370; 16 would be 8928), the newest ones c17..c31. 8370 is below the compaction limit
         0.7 x W = 11468.8, so the feed does not compact; the question's request adds about 2100 tokens of system text and tools (measured: a first version with the plan's
         plain 0.6 x W fed 17 pairs, 9486, and the request was 11,609 tokens, over 0.7 x W, so margin-cli folded it in `ask`): 10.5K, below 11468, so asking does not compact.
  oracle: the answer session is c1 only -> 1 pair, no compaction anywhere.
The scripted model answers "Note zero." to the question in every arm; what is checked is what the arm FED and which tools it OFFERED.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from margin_bench.e2e import run
from margin_bench.e2e.results import Key, ResultStore
from margin_bench.e2e.testing import compact_raw, margin_cli, write_script

pytestmark = pytest.mark.skipif(os.environ.get("LME_E2E_STACK") != "1", reason="the scripted-stack test runs when LME_E2E_STACK=1 (needs uv, node and MARGIN_CLI)")
WINDOW = 16384


@pytest.fixture(scope="module")
def cli() -> Path:
    for tool in ("uv", "node"):
        if shutil.which(tool) is None:
            pytest.fail(f"LME_E2E_STACK=1 needs `{tool}` on PATH")
    path = margin_cli()
    if path is None:
        pytest.fail("LME_E2E_STACK=1 needs MARGIN_CLI=<margin-cli>/dist/bin.js")
    return path


def run_arm(cli: Path, neutral_dir: Path, arm: str) -> tuple[Path, dict[str, object]]:
    questions = neutral_dir / "q.json"
    questions.write_text(json.dumps(compact_raw(31)), encoding="utf-8")
    work = neutral_dir / "work"
    argv = ["--cli", str(cli), "--work", str(work), "--questions", str(questions), "--servers", "fake", "--script", str(write_script(neutral_dir)), "--mode", "1",
            "--window", str(WINDOW), "--arm", arm]
    assert run.main(argv) == 0
    return work, ResultStore(work).read(Key("cq", 1, WINDOW, arm, False))


def fed_turns(work: Path) -> Path:
    """The one fed chat's turns file: feeds are keyed by a neutral hashed id (`feeds/<id>/turns.jsonl`), the arm's name is not in the path."""
    found = list((work / "feeds").glob("*/turns.jsonl"))
    assert len(found) == 1, found
    return found[0]


def offered_tools(work: Path) -> set[str]:
    path = next((work / "logs").glob(f"*/servers-{WINDOW}/chat-requests.jsonl"))
    names: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        for tool in json.loads(line).get("tools", []):
            names.add(tool["function"]["name"])
    return names


def test_floor_feeds_the_newest_15_pairs_without_compacting_and_offers_no_chat_search(cli: Path, neutral_dir: Path) -> None:
    work, got = run_arm(cli, neutral_dir, "floor")
    assert got["arm"] == "floor" and got["answer"] == "Note zero." and got["cli_exit_code"] == 0 and got["compactions"] == [] and got["compaction_failed"] == 0
    rows = [json.loads(line) for line in fed_turns(work).read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 30 and rows[0]["content"].startswith("user 17") and rows[-2]["content"].startswith("user 31")
    assert got["notes"] == ["floor kept 15 of 31 pairs (newest first, at most 8468 estimated tokens)"]
    commands = got["commands"]
    assert isinstance(commands, list) and "--no-search-chats" in commands[-1] and "--no-cwd" in commands[-1]
    assert "search_chats" not in offered_tools(work)  # the flag reached the model's request
    assert got["tool_calls"] == []


def test_oracle_feeds_only_the_evidence_session_and_keeps_the_normal_tools(cli: Path, neutral_dir: Path) -> None:
    work, got = run_arm(cli, neutral_dir, "oracle")
    assert got["arm"] == "oracle" and got["answer"] == "Note zero." and got["compactions"] == []
    rows = [json.loads(line) for line in fed_turns(work).read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2 and rows[0]["content"].startswith("user 1 ")
    assert got["notes"] == ["oracle fed 1 evidence session(s) of 31"]
    commands = got["commands"]
    assert isinstance(commands, list) and "--no-search-chats" not in commands[-1]
    assert "search_chats" in offered_tools(work)
