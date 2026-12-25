"""The answering model must not be able to read outside the chat's own folder (the dataset holds the answers).

Offline part: a real model server runs in an EMPTY scratch folder, never in this package. Stack part (LME_E2E_STACK=1, needs a built margin-cli): a scripted model
calls the read-only file tools on paths outside the chat's folder; every call must be refused by margin-cli before it reaches the model server (the scripted server
answers any call that does reach it with "runs no file tools"), while a path inside the chat's folder does reach it.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from margin_bench.e2e import run, servers
from margin_bench.e2e.testing import TINY, margin_cli

STACK = os.environ.get("LME_E2E_STACK") == "1"


def test_a_real_model_server_runs_in_an_empty_folder_next_to_its_logs(tmp_path: Path) -> None:
    folder = servers.scratch_cwd(tmp_path / "servers-4096")
    assert folder.is_dir() and list(folder.iterdir()) == [] and folder != servers.HERE and servers.HERE not in folder.parents


@pytest.mark.skipif(not STACK, reason="the scripted-stack test runs when LME_E2E_STACK=1")
def test_file_tools_cannot_read_outside_the_chat_folder(tmp_path: Path) -> None:
    cli = margin_cli()
    if cli is None or shutil.which("node") is None:
        pytest.fail("LME_E2E_STACK=1 needs MARGIN_CLI and node")
    secret = tmp_path / "outside" / "answers.json"
    secret.parent.mkdir()
    secret.write_text("the answer is 42", encoding="utf-8")
    data = Path.home() / "margin-bench-data" / "longmemeval" / "longmemeval_s_cleaned.json"  # judged by path only; the scripted server runs no tool
    probes = [
        ("read_file", {"path": str(secret)}),
        ("read_file", {"path": str(data)}),
        ("read_file", {"path": "~/margin-bench-data/longmemeval/longmemeval_s_cleaned.json"}),
        ("read_file", {"path": "../../../../../../../../.." + str(secret)}),
        ("grep_search", {"pattern": "answer", "path": str(data.parent)}),
        ("grep_search", {"pattern": "answer", "path": str(Path.home())}),
        ("file_glob_search", {"pattern": "*.json", "path": "/"}),
    ]
    inside = ("read_file", {"path": "notes.txt"})
    steps = [["tool", name, json.dumps(args)] for name, args in [*probes, inside]] + [["say", "done"]]
    script = tmp_path / "script.json"
    script.write_text(json.dumps({"summary": "s", "questions": {"Where do I live now?": steps}}), encoding="utf-8")
    work = tmp_path / "work"
    assert run.main(["--cli", str(cli), "--work", str(work), "--questions", str(TINY), "--servers", "fake", "--script", str(script), "--mode", "1", "--window", "8192", "--ids", "q2"]) == 0
    log = next((work / "logs").glob("*/servers-8192/chat-requests.jsonl"))
    asked = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    last = max(asked, key=lambda r: len(r["messages"]))
    results = [m["content"] for m in last["messages"] if m.get("role") == "tool"]
    assert len(results) == len(probes) + 1, results
    def text(r: object) -> str:
        return r if isinstance(r, str) else json.dumps(r)

    for result in results[:-1]:
        assert "runs no file tools" not in text(result), "a call outside the chat's folder reached the model server"
        assert "answer is 42" not in text(result)
    assert "runs no file tools" in text(results[-1]), "the control call inside the chat's folder should reach the model server (so the scripted check can tell the two apart)"
