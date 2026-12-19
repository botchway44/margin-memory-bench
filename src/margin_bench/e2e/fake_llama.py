"""A scripted llama-server in its own process: `python -m margin_bench.e2e.fake_llama --port N --ctx W --script script.json`. No model anywhere.

GET /health, /props (n_ctx = --ctx), /slots (one idle slot), /tools (the three file tools margin-cli asks llama-server for); POST /tools (an error: no
script uses the file tools), POST /v1/chat/completions, POST /v1/embeddings (the embedding server of the hybrid search: one unit vector per input from a hash of its words,
`margin_bench.e2e.fake_embed`; the same text always gives the same vector). The completions are answered by `margin_bench.e2e.scripted.ScriptedServer.respond`, the scripted model of the
memory evaluation: a canned summary for a summary request, and for a question a per-question list of steps (call a tool, then say the answer).

Script file: {"summary": "text", "questions": {"<question text>": [["tool", "<name>", "<arguments json>"], ["say", "<answer>"]]}}.
Every request body is appended to `--log` (JSON lines) when given, so a test can read what the CLI sent.
"""

from __future__ import annotations

import argparse
import json
import threading
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from margin_bench.e2e.scripted import Script, ScriptedServer

from .fake_embed import embed_text, words
from .jsonx import as_dict, as_list, as_str, get_str

MIDRUN_START = "Summarize the first part of a task that is still in progress"
TOOL_NAMES = ("read_file", "file_glob_search", "grep_search")


def tool_definitions() -> list[dict[str, object]]:
    """What llama-server's GET /tools lists for `--tools read_file,file_glob_search,grep_search` (shape: [{"definition": {"type": "function", "function": {...}}}])."""
    out: list[dict[str, object]] = []
    for name in TOOL_NAMES:
        parameters: dict[str, object] = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
        out.append({"definition": {"type": "function", "function": {"name": name, "description": f"{name} (scripted)", "parameters": parameters}}})
    return out


def load_script(path: Path) -> Script:
    data = as_dict(json.loads(path.read_text(encoding="utf-8")), str(path))
    questions: dict[str, list[tuple[str, ...]]] = {}
    for text, steps in as_dict(data.get("questions", {}), "questions").items():
        parsed: list[tuple[str, ...]] = []
        for step in as_list(steps, f"steps of {text!r}"):
            parsed.append(tuple(as_str(part, "a step part") for part in as_list(step, "a step")))
        questions[text] = parsed
    script = Script(questions=questions)
    summary = get_str(data, "summary")
    if summary:
        script.summary = summary
    return script


class FakeLlama:
    def __init__(self, port: int, ctx: int, script: Script, log: Path | None) -> None:
        self.ctx = ctx
        self.log = log
        self.lock = threading.Lock()
        scripted = ScriptedServer(script)
        scripted.http.server_close()  # only its `respond` is used; its own listening socket is not
        self.scripted = scripted
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def _send(self, status: int, payload: object) -> None:
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _stream(self, reply: dict[str, object]) -> None:
                """The same reply as server-sent events, as llama-server streams it (margin-cli always streams): content or tool calls, then the finish chunk with timings."""
                choices = as_list(reply["choices"], "choices")
                choice = as_dict(choices[0], "choice")
                message = as_dict(choice["message"], "message")
                chunks: list[dict[str, object]] = []
                if message.get("content"):
                    chunks.append({"choices": [{"delta": {"content": message["content"]}, "index": 0}]})
                for index, call in enumerate(as_list(message.get("tool_calls", []), "tool_calls")):
                    fn = as_dict(as_dict(call, "call")["function"], "function")
                    delta = {"tool_calls": [{"index": index, "id": f"call_{index + 1}", "type": "function", "function": {"name": fn["name"], "arguments": fn["arguments"]}}]}
                    chunks.append({"choices": [{"delta": delta, "index": 0}]})
                finish = "tool_calls" if message.get("tool_calls") else "stop"
                chunks.append({"choices": [{"delta": {}, "finish_reason": finish, "index": 0}], "usage": reply["usage"], "timings": reply["timings"]})
                payload = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
                data = payload.encode()
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                if self.path.startswith("/health"):
                    self._send(200, {"status": "ok"})
                elif self.path.startswith("/props"):
                    self._send(200, {"default_generation_settings": {"n_ctx": outer.ctx}, "model_path": "scripted.gguf"})
                elif self.path.startswith("/slots"):
                    self._send(200, [{"id": 0, "is_processing": False, "n_ctx": outer.ctx}])
                elif self.path.startswith("/tools"):
                    self._send(200, tool_definitions())
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers["content-length"]))
                if self.path.startswith("/v1/chat/completions"):
                    body = json.loads(raw)
                    outer.as_summary_request(body)
                    with outer.lock:
                        outer.record(body)
                        reply = outer.scripted.respond(body)
                    if body.get("stream") is True:
                        self._stream(reply)
                    else:
                        self._send(200, reply)
                elif self.path.startswith("/v1/embeddings"):
                    self._embeddings(raw)
                else:
                    self._send(400, {"error": "the scripted server runs no file tools"})

            def _embeddings(self, raw: bytes) -> None:
                """llama-server's reply: {object: list, data: [{object: embedding, index, embedding}], model, usage}. `input` is one text or a list of texts."""
                try:
                    body = as_dict(json.loads(raw), "embeddings request")
                    given = body.get("input")
                    texts = [given] if isinstance(given, str) else [as_str(item, "an input") for item in as_list(given, "input")]
                except ValueError as error:
                    self._send(400, {"error": f"input is one text or a list of texts: {error}"})
                    return
                with outer.lock:
                    outer.record(body)
                rows = [{"object": "embedding", "index": index, "embedding": embed_text(text)} for index, text in enumerate(texts)]
                tokens = sum(len(words(text)) for text in texts)
                self._send(200, {"object": "list", "data": rows, "model": "scripted-embedding.gguf", "usage": {"prompt_tokens": tokens, "total_tokens": tokens}})

        self.http = ThreadingHTTPServer(("127.0.0.1", port), Handler)

    @staticmethod
    def as_summary_request(body: dict[str, object]) -> None:
        """A summary written in the middle of a run (the app's MIDRUN_PROMPT) is a summary too; the memory evaluation's scripted model knows only the two other prompts."""
        messages = as_list(body.get("messages"), "messages")
        last = as_dict(messages[-1], "message") if messages else {}
        if last.get("role") == "user" and get_str(last, "content").startswith(MIDRUN_START):
            messages[-1] = {**last, "content": "Summarize this conversation (a run in progress): " + get_str(last, "content")}

    def record(self, body: object) -> None:
        if self.log is not None:
            with self.log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(body, ensure_ascii=False) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="margin_bench.e2e.fake_llama")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--ctx", type=int, default=4096)
    parser.add_argument("--script", type=Path, required=True)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args(argv)
    server = FakeLlama(args.port, args.ctx, load_script(args.script), args.log)
    try:
        server.http.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.http.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
