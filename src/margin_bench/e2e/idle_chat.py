"""An idle stand-in for the chat model during a feed with the store's background jobs ON (docs: the features-on design note).

The store never asks the chat model to write anything in a feed. It only asks `GET /slots` whether the chat model is busy, and a model it cannot reach counts as busy, so
every background job would wait. This server answers `/slots` as idle (and `/health`, `/props`) and REFUSES every other request with 503 after appending it to the log, so
the run can prove the chat model was never asked to write: `requests(log)` is the number of refused requests (any POST at all).
`python -m margin_bench.e2e.idle_chat --port N --log requests.jsonl`
"""

from __future__ import annotations

import argparse
import json
import threading
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def requests(log: Path) -> int:
    """How many requests the stub refused (lines in its log); 0 when the log does not exist."""
    return len([line for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]) if log.is_file() else 0


class IdleChat:
    def __init__(self, port: int, log: Path) -> None:
        self.log = log
        self.lock = threading.Lock()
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

            def do_GET(self) -> None:
                if self.path.startswith("/slots"):
                    self._send(200, [{"id": 0, "is_processing": False}])
                elif self.path.startswith("/health"):
                    self._send(200, {"status": "ok"})
                elif self.path.startswith("/props"):
                    self._send(200, {"default_generation_settings": {"n_ctx": 4096}})
                else:
                    outer.refuse(self.command, self.path, b"")
                    self._send(503, {"error": "the idle chat model does not answer"})

            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("content-length") or 0))
                outer.refuse(self.command, self.path, raw)
                self._send(503, {"error": "the idle chat model does not write"})

        self.http = ThreadingHTTPServer(("127.0.0.1", port), Handler)

    def refuse(self, method: str, path: str, raw: bytes) -> None:
        with self.lock, self.log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"method": method, "path": path, "bytes": len(raw)}) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="margin_bench.e2e.idle_chat")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args(argv)
    server = IdleChat(args.port, args.log)
    try:
        server.http.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.http.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
