"""The paper-oracle arm against a scripted llama-server: one chat call, the paper's prompt, a result file in the same schema (C-434, slice S3)."""

from __future__ import annotations

import json
from pathlib import Path

from margin_bench.e2e import paper
from margin_bench.e2e.cli import MarginCli
from margin_bench.e2e.procs import ProcessManager
from margin_bench.e2e.results import Key, ResultStore
from margin_bench.e2e.runner import Context
from margin_bench.e2e.servers import ServerSpec, start_servers
from margin_bench.e2e.testing import paper_question


def test_paper_oracle_sends_the_papers_prompt_once_and_writes_a_result(tmp_path: Path) -> None:
    question = paper_question()
    script = tmp_path / "script.json"
    script.write_text(json.dumps({"summary": "unused", "questions": {paper.prompt(question): [["say", "  In Lisbon.  "]]}}), encoding="utf-8")
    work = tmp_path / "work"
    with ProcessManager(work / "logs") as procs:
        servers = start_servers(procs, ServerSpec("fake", script), 65536, work / "logs" / "servers")
        ctx = Context(MarginCli(Path("not-used.js"), procs), procs, ResultStore(work), work, "run-1", "cfg-hash", {"kind": "test"}, False)
        result = paper.run_question(ctx, question, 65536, servers)
    got = ResultStore(work).read(Key("pq", 1, 65536, "paper-oracle", False))
    assert got["answer"] == "In Lisbon." and result.answer == "In Lisbon."  # stripped, as the paper strips the completion
    assert got["arm"] == "paper-oracle" and got["mode"] == 1 and got["window"] == 65536 and got["exit"] == "done" and got["feed"] == "paper-prompt"
    assert got["qtype"] == "multi-session" and got["abstention"] is False and got["tool_calls"] == [] and got["commands"] == []
    assert isinstance(got["prompt_n"], int) and got["prompt_n"] > 0 and isinstance(got["predicted_n"], int)
    notes = got["notes"]
    assert isinstance(notes, list) and notes[0].startswith("outside Margin")
    # exactly one request reached the chat server: one user message that is the prompt, temperature 0, the fixed seed, no tools and no thinking switch
    requests = [json.loads(line) for line in next((work / "logs").glob("servers/chat-requests.jsonl")).read_text(encoding="utf-8").splitlines()]
    assert len(requests) == 1
    body = requests[0]
    assert body["messages"] == [{"role": "user", "content": paper.prompt(question)}]
    assert body["temperature"] == 0 and body["seed"] == 20261217 and "tools" not in body and "chat_template_kwargs" not in body and not body.get("stream")
    # the summary server was never asked
    summaries = work / "logs" / "servers" / "summary-requests.jsonl"
    assert not summaries.exists() or summaries.read_text(encoding="utf-8") == ""
