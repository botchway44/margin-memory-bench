"""Vendored from Margin (store/tests/memeval/scripted.py, a standard-library-only file; see docs/PROVENANCE.md) so the offline tests need no Margin checkout.

A scripted llama-server for the offline test: no model anywhere. It answers a summary request with canned text, and a question
by a script per question (answer at once, or call tools first, then answer). It also keeps a crude prompt cache so the re-read
measurement has something to measure: `timings.prompt_n` is the part of the prompt that differs from the previous request."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Self


@dataclass
class Script:
    """question text -> list of steps. A step is ('tool', name, arguments-json) or ('say', text); a step is used after the
    previous step's tool result arrives. Questions with no script get 'I do not have that.'"""
    questions: dict[str, list[tuple[str, ...]]] = field(default_factory=dict)
    summary: str = "A summary that mentions nothing special."
    truncate_first: int = 0  # the first summary requests end at the token limit (finish_reason length), as a runaway small model does
    requests: list[dict] = field(default_factory=list)


def _chars(messages: list[dict]) -> list[str]:
    return [json.dumps(m, sort_keys=True) for m in messages]


class ScriptedServer:
    def __init__(self, script: Script) -> None:
        self.script = script
        self.last: list[str] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                reply = json.dumps(outer.respond(body)).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}"
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)

    def __enter__(self) -> Self:
        self.thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.http.shutdown()
        self.http.server_close()

    def respond(self, body: dict) -> dict:
        messages = body["messages"]
        self.script.requests.append(body)
        flat = _chars(messages)
        common = 0
        for a, b in zip(flat, self.last):
            if a != b:
                break
            common += 1
        prompt_n = max(1, sum(len(s) for s in flat[common:]) // 4)
        cache_n = sum(len(s) for s in flat[:common]) // 4
        self.last = flat
        message: dict = {"role": "assistant", "content": ""}
        last = messages[-1]
        finish = "stop"
        if last["role"] == "user" and str(last["content"]).startswith(("Summarize this conversation", "You write a short note about one part")):  # a summary, or a summary-tree node
            asked = sum(1 for r in self.script.requests if str(r["messages"][-1]["content"]).startswith(("Summarize this conversation", "You write a short note about one part")))
            message["content"] = self.script.summary
            finish = "length" if asked <= self.script.truncate_first else "stop"
        elif body.get("max_tokens") == 1:
            message["content"] = "x"
        else:
            question = next((m["content"] for m in reversed(messages) if m["role"] == "user" and m["content"] in self.script.questions), None)
            steps = self.script.questions.get(question or "", [("say", "I do not have that.")])
            done = sum(1 for m in messages[len(messages) - self._since_question(messages):] if m["role"] == "tool")
            step = steps[min(done, len(steps) - 1)]
            if step[0] == "tool" and body.get("tools"):
                message["tool_calls"] = [{"id": f"call_{done}", "type": "function", "function": {"name": step[1], "arguments": step[2]}}]
            else:
                message["content"] = step[1] if step[0] == "say" else "I do not have that."
        total = sum(len(s) for s in flat) // 4
        return {"model": "scripted", "choices": [{"message": message, "finish_reason": finish}],
                "usage": {"prompt_tokens": total, "completion_tokens": 5}, "timings": {"prompt_n": prompt_n, "cache_n": cache_n}}

    def _since_question(self, messages: list[dict]) -> int:
        for i in range(len(messages) - 1, -1, -1):
            if messages[i]["role"] == "user" and messages[i]["content"] in self.script.questions:
                return len(messages) - i
        return len(messages)
