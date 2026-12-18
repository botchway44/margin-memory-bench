"""A scripted store for the proxy tests: a raw HTTP/1.1 server that answers fixed routes with fixed bytes (no Date or Server header, so two runs are byte-comparable)
and records every request it receives. It parses requests on its own, apart from the proxy code under test. Also a fake embedder with fixed vectors."""

from __future__ import annotations

import hashlib
import json
import socket
import socketserver
import threading
from array import array
from dataclasses import dataclass, field
from typing import Self

from margin_bench.e2e.procs import pick_port

CONVS: list[dict[str, object]] = [{"id": "c1", "workspaceId": "w"}, {"id": "c2", "workspaceId": "w"}, {"id": "c3", "workspaceId": "other"}]
PAGES = {1: "page one text", 2: "page two text", 3: "page three text", 4: "page four text"}
PAGE_EXTRAS: dict[int, str] = {}  # per page: markdown sections the store keeps on the page besides the person's words (thinking, tool calls); a test sets them


def page_markdown(number: int) -> str:
    """The page as `Notebook._write_page` writes it: the person's words, anything the test adds (thinking, tool traffic), then the answer is left out unless the test adds one."""
    return f"# Page {number}\n\n## The person (2026-12-01 09:00)\n{PAGES[number]}\n" + PAGE_EXTRAS.get(number, "")


INDEX = "# Notebook index\npage | when | what the person asked | tools\n\n" + "".join(f"{n} | 12-01 09:00 | ask {n} | -\n" for n in PAGES)
NOTEBOOK_FOUND = [{"page": 3, "score": 4.2, "snippet": "snip three"}, {"page": 1, "score": 1.1, "snippet": "snip one"}]
MESSAGES: list[dict[str, object]] = [
    {"id": "m1", "convId": "c1", "role": "user", "content": "msg one", "timestamp": 1000},
    {"id": "m2", "convId": "c1", "role": "assistant", "content": "msg two", "timestamp": 2000},
    {"id": "m3", "convId": "c2", "role": "user", "content": "msg three", "timestamp": 3000},
    {"id": "m4", "convId": "c2", "role": "assistant", "content": "msg four", "timestamp": 4000},
    {"id": "m5", "convId": "c2", "role": "user", "content": "msg five", "timestamp": 5000},
    {"id": "tool", "convId": "c1", "role": "tool", "content": "tool output", "timestamp": 6000},
    {"id": "syn", "convId": "c1", "role": "user", "content": "synthetic", "timestamp": 7000, "isSynthetic": True},
    {"id": "other", "convId": "c3", "role": "user", "content": "elsewhere", "timestamp": 8000},
]
FTS_ITEMS: list[dict[str, object]] = [
    {"id": "m4", "convId": "c2", "kind": "message", "role": "assistant", "timestamp": 4000, "snippet": "[four]", "score": 3.0},
    {"id": "m2", "convId": "c1", "kind": "message", "role": "assistant", "timestamp": 2000, "snippet": "[two]", "score": 2.0},
    {"id": "c2", "convId": "c2", "kind": "chat", "role": "", "timestamp": 0, "snippet": "[name]", "score": 1.0},
]


def j(body: object) -> bytes:
    return json.dumps(body).encode()


def reply(status: int, body: bytes, extra: bytes = b"", reason: str = "OK") -> bytes:
    return f"HTTP/1.1 {status} {reason}\r\ncontent-type: application/json\r\ncontent-length: {len(body)}\r\n".encode() + extra + b"\r\n" + body


def chunked(parts: list[bytes], trailer: bytes = b"") -> bytes:
    body = b"".join(f"{len(p):x};ext=1\r\n".encode() + p + b"\r\n" for p in parts) + b"0\r\n" + trailer + b"\r\n"
    return b"HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ntransfer-encoding: chunked\r\nx-odd: a\r\nX-Odd: b\r\n\r\n" + body


@dataclass
class Seen:
    method: str
    target: str
    head: bytes
    body: bytes

    def digest(self, port: int) -> str:
        """A hash of the request as the store received it (the store's own port written as PORT, so two stores compare)."""
        return hashlib.sha256(self.head.replace(f"127.0.0.1:{port}".encode(), b"127.0.0.1:PORT") + b"\0" + self.body).hexdigest()


@dataclass
class State:
    seen: list[Seen] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


class _Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        owner = self.server
        if not isinstance(owner, FakeStore):
            raise TypeError("a handler without its fake store")
        while True:
            lines = []
            while True:
                line = self.rfile.readline(65537)
                if not line:
                    return
                lines.append(line)
                if line == b"\r\n":
                    break
            head = b"".join(lines)
            method, target, _ = lines[0].decode().split(" ", 2)
            names = {raw.split(b":")[0].strip().lower(): raw.split(b":", 1)[1].strip() for raw in lines[1:-1]}
            if names.get(b"transfer-encoding") == b"chunked":
                body = b""
                while True:
                    size = int(self.rfile.readline().split(b";")[0], 16)
                    if size == 0:
                        self.rfile.readline()
                        break
                    body += self.rfile.read(size)
                    self.rfile.read(2)
            else:
                body = self.rfile.read(int(names.get(b"content-length", b"0")))
            with owner.state.lock:
                owner.state.seen.append(Seen(method, target, head, body))
            self.wfile.write(owner.answer(method, target, body))
            if names.get(b"connection") == b"close":
                return


class FakeStore(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self) -> None:
        self.port = pick_port()
        super().__init__(("127.0.0.1", self.port), _Handler)
        self.state = State()
        self.messages = list(MESSAGES)
        self.fts_items = FTS_ITEMS
        self.search_reply: bytes | None = None  # a fixed body for the two search routes (a reply that is not the expected shape)
        self._thread = threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.shutdown()
        self.server_close()

    def answer(self, method: str, target: str, body: bytes) -> bytes:
        path, _, query = target.partition("?")
        if path == "/api/plain":
            return reply(200, b'{"ok": true}', b"x-fixed: 1\r\nX-Fixed: 2\r\n")
        if path == "/api/echo":
            return reply(200, body)
        if path == "/api/chunked":
            return chunked([b"alpha ", b"beta", b" gamma"], b"x-trailer: t\r\n")
        if path == "/api/missing":
            return reply(404, b'{"error": "no"}', reason="Not Found")
        if path == "/api/head":
            return b"HTTP/1.1 200 OK\r\ncontent-length: 12\r\n\r\n" if method == "HEAD" else reply(200, b"x" * 12)
        if path == "/api/conversations":
            return reply(200, j(CONVS))
        if path == "/api/messages/query":
            wanted = json.loads(body)["value"]
            return reply(200, j([m for m in self.messages if m["convId"] in wanted]))
        if path == "/api/notebook":
            if "what=index" in query:
                return reply(200, j({"index": INDEX}))
            if "what=page" in query:
                return reply(200, j({"page": page_markdown(int(query.split("page=")[1].split("&")[0]))}))
            if self.search_reply is not None:
                return reply(200, self.search_reply)
            return reply(200, j({"found": NOTEBOOK_FOUND, "episodes": [{"ep": 1}]}))
        if path == "/api/search/messages":
            if self.search_reply is not None:
                return reply(200, self.search_reply)
            return reply(200, j({"items": self.fts_items, "nextCursor": "more", "hasMore": True}))
        return reply(404, b"{}", reason="Not Found")


def exchange(port: int, raw: bytes) -> bytes:
    """Send raw request bytes, read until the server closes (the last request says `Connection: close`)."""
    with socket.create_connection(("127.0.0.1", port), timeout=20) as sock:
        sock.sendall(raw)
        out = b""
        while block := sock.recv(65536):
            out += block
    return out


class FakeDense:
    """Fixed vectors: `docs` maps a text to its (unit) vector, `queries` a question to its vector. Counts calls and texts."""

    chunk_chars = 10_000
    key = "fake"

    def __init__(self, docs: dict[str, tuple[float, float]], queries: dict[str, tuple[float, float]]) -> None:
        self.vectors, self.question = docs, queries
        self.docs_calls = 0
        self.texts: list[str] = []
        self.query_calls = 0

    def docs(self, texts: list[str]) -> list[array[float]]:
        self.docs_calls += 1
        self.texts += texts
        return [array("f", self.vectors[t]) for t in texts]

    def query(self, text: str) -> array[float]:
        self.query_calls += 1
        return array("f", self.question[text])
