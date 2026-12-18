"""The hybrid arm through a REAL margin-cli and a real throwaway store, with the scripted chat model and a REAL bge-small embedding server on the CPU (C-434, slice S4). Gated:

    MARGIN_REPO=<margin checkout> LME_E2E_STACK=1 MARGIN_CLI=<margin checkout>/ui/apps/margin-cli/dist/bin.js PATH=/opt/homebrew/opt/node@24/bin:$PATH uv run pytest -q tests/e2e/test_hybrid_stack.py

It needs `llama-server` on PATH and the bge-small file in the bench data folder (margin_bench.retrieval.models). `ask` is pointed at the proxy; the scripted model calls `search_chats`, whose reply the
proxy re-ranks, and the result records the retrieval that was active and the embedding model's sha256.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from margin_bench.e2e import run
from margin_bench.e2e.results import Key, ResultStore
from margin_bench.e2e.testing import SCRIPT, TINY, margin_cli
from margin_bench.retrieval.models import MODELS

pytestmark = pytest.mark.skipif(os.environ.get("LME_E2E_STACK") != "1", reason="the scripted-stack test runs when LME_E2E_STACK=1 (needs uv, node, MARGIN_CLI, llama-server and bge-small)")


@pytest.fixture(scope="module")
def cli() -> Path:
    for tool in ("uv", "node", "llama-server"):
        if shutil.which(tool) is None:
            pytest.fail(f"LME_E2E_STACK=1 needs `{tool}` on PATH")
    path = margin_cli()
    if path is None:
        pytest.fail("LME_E2E_STACK=1 needs MARGIN_CLI=<margin-cli>/dist/bin.js")
    if not MODELS["bge-small"].path().is_file():
        pytest.fail(f"LME_E2E_STACK=1 needs the bge-small file at {MODELS['bge-small'].path()}")
    return path


def write_hybrid_script(folder: Path) -> Path:
    """q2 is answered after a `search_chats` call that sends the word search (`by_matches`; the plain `query` of the shared script makes no word search) and a `notebook_search`."""
    asks = [["tool", "search_chats", json.dumps({"by_matches": ["live"]})], ["tool", "notebook_search", json.dumps({"query": "live"})], ["say", "Lisbon"]]
    path = folder / "hybrid-script.json"
    path.write_text(json.dumps({**SCRIPT, "questions": {"Where do I live now?": asks}}), encoding="utf-8")
    return path


@pytest.mark.parametrize("mode", [1, 2])
def test_hybrid_answers_through_the_proxy_and_records_the_retrieval(cli: Path, neutral_dir: Path, mode: int) -> None:
    work = neutral_dir / "work"
    argv = ["--cli", str(cli), "--work", str(work), "--questions", str(TINY), "--servers", "fake", "--script", str(write_hybrid_script(neutral_dir)), "--mode", str(mode), "--window", "4096",
            "--ids", "q2", "--arm", "hybrid"]
    assert run.main(argv) == 0
    got = ResultStore(work).read(Key("q2", mode, 4096, "hybrid", False))
    assert got["arm"] == "hybrid" and got["answer"] == "Lisbon" and got["cli_exit_code"] == 0
    calls = got["tool_calls"]
    assert isinstance(calls, list) and [c["name"] for c in calls] == ["search_chats", "notebook_search"] and all(c["isError"] is False and c["chars"] > 0 for c in calls)
    versions = got["versions"]
    assert isinstance(versions, dict)
    retrieval = versions["retrieval"]
    assert isinstance(retrieval, dict) and retrieval["active"] == "hybrid" and retrieval["embedding_model"] == "bge-small"
    sha = retrieval["embedding_sha256"]
    assert isinstance(sha, str) and len(sha) == 64
    assert retrieval["rerank"] is True and retrieval["replies_reranked"] == 2 - retrieval["replies_kept"] and retrieval["replies_reranked"] >= 1
    assert isinstance(retrieval["indexed_chats"], int) and retrieval["indexed_chats"] >= 1
    commands = got["commands"]
    assert isinstance(commands, list)
    asked, fed = commands[-1], next(c for c in commands if len(c) > 2 and c[2] == "ingest")
    assert isinstance(asked, list) and isinstance(fed, list)
    assert asked[asked.index("--store") + 1] != fed[fed.index("--store") + 1]  # ask went to the proxy, the feed straight to the store
