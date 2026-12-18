"""A transparent HTTP proxy in front of the throwaway store (docs/plans/longmemeval-adapter.md section 3, slice S4).

It relays HTTP/1.1 at the byte level: the request line and the header lines are copied as received (only `Host` is set to the store's own, so the store sees what a
direct client would send), a body is copied with its own framing (Content-Length, or the chunks with their sizes, extensions and trailers), and the store's reply goes back
the same way: status line, header lines, body bytes, chunk boundaries. One client connection is one store connection, so keep-alive behaves as it would without the proxy.

The one exception is a `Rewriter`. When one is installed and `wants(method, target)` is true for a request, the proxy holds that reply, asks the rewriter for a new body,
and sends the reply with its own Content-Length (all other header lines kept). The rewriter returns None to keep the original reply, which then goes out byte for byte.
Without a rewriter nothing is ever held, parsed or changed.

The proxy only ever connects to the one store port it was given, and refuses the owner's live ports (8123, 8124, 6026, 8888), as the listening side and as the store side.
"""

from __future__ import annotations

import socket
import socketserver
import threading
from collections.abc import Callable
from io import BufferedIOBase
from typing import Protocol, Self

from .procs import pick_port, refuse_live_port

LOOPBACK = "127.0.0.1"
LINE_LIMIT = 65537
BLOCK = 65536
TIMEOUT = 900.0
Header = tuple[str, str]


class ProxyError(RuntimeError):
    """The peer sent something that is not HTTP/1.1 framing the proxy can relay."""


class Rewriter(Protocol):
    def wants(self, method: str, target: str) -> bool: ...

    def rewrite(self, target: str, status: int, body: bytes) -> bytes | None: ...


def read_head(stream: BufferedIOBase) -> list[bytes] | None:
    """The start line and header lines, each with its line ending, ending with the blank line; None at a clean end of the connection."""
    first = stream.readline(LINE_LIMIT)
    if not first:
        return None
    lines = [first]
    while True:
        line = stream.readline(LINE_LIMIT)
        if not line:
            raise ProxyError("the connection ended inside the headers")
        lines.append(line)
        if line in (b"\r\n", b"\n"):
            return lines


def headers_of(lines: list[bytes]) -> list[Header]:
    out: list[Header] = []
    for raw in lines[1:-1]:
        name, _, value = raw.decode("latin-1").partition(":")
        out.append((name.strip().lower(), value.strip()))
    return out


def first(headers: list[Header], name: str) -> str | None:
    return next((v for n, v in headers if n == name), None)


def framing_of(headers: list[Header], has_body: bool, close_ends_body: bool) -> tuple[str, int]:
    """("none", 0), ("length", n), ("chunked", 0) or ("close", 0): how the body that follows these headers is delimited."""
    if not has_body:
        return "none", 0
    coding = first(headers, "transfer-encoding")
    if coding is not None and "chunked" in coding.lower():
        return "chunked", 0
    length = first(headers, "content-length")
    if length is not None:
        if not length.isdigit():
            raise ProxyError(f"bad Content-Length {length!r}")
        return "length", int(length)
    return ("close", 0) if close_ends_body else ("none", 0)


def _exact(stream: BufferedIOBase, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise ProxyError("the connection ended inside a body")
    return data


def copy_body(stream: BufferedIOBase, framing: tuple[str, int], sink: Callable[[bytes], object]) -> bytes:
    """Hand the body to `sink` exactly as it arrived (framing bytes included) and return the DECODED body."""
    kind, size = framing
    decoded = bytearray()
    if kind == "length":
        left = size
        while left:
            block = _exact(stream, min(BLOCK, left))
            sink(block)
            decoded += block
            left -= len(block)
    elif kind == "chunked":
        while True:
            line = stream.readline(LINE_LIMIT)
            sink(line)
            try:
                count = int(line.split(b";")[0].strip(), 16)
            except ValueError as error:
                raise ProxyError(f"bad chunk size line {line[:40]!r}") from error
            if count == 0:
                while True:  # the trailers, up to the blank line
                    trailer = stream.readline(LINE_LIMIT)
                    sink(trailer)
                    if trailer in (b"\r\n", b"\n", b""):
                        return bytes(decoded)
            block = _exact(stream, count)
            sink(block + _exact(stream, 2))
            decoded += block
    elif kind == "close":
        while block := stream.read(BLOCK):
            sink(block)
            decoded += block
    return bytes(decoded)


def _host_fixed(lines: list[bytes], port: int) -> bytes:
    """The request head with its Host line set to the store's own (a direct client would have sent that)."""
    out = [lines[0]]
    for raw in lines[1:-1]:
        out.append(f"Host: {LOOPBACK}:{port}\r\n".encode() if raw.split(b":")[0].strip().lower() == b"host" else raw)
    out.append(lines[-1])
    return b"".join(out)


def _head_with_length(lines: list[bytes], length: int) -> bytes:
    kept = [raw for raw in lines[1:-1] if raw.split(b":")[0].strip().lower() not in (b"content-length", b"transfer-encoding")]
    return b"".join([lines[0], *kept, f"Content-Length: {length}\r\n".encode(), lines[-1]])


class _Handler(socketserver.StreamRequestHandler):
    def _owner(self) -> _Server:
        if not isinstance(self.server, _Server):
            raise ProxyError("a handler without its proxy server")
        return self.server

    def handle(self) -> None:
        port = self._owner().store_port
        try:
            upstream = socket.create_connection((LOOPBACK, port), timeout=TIMEOUT)
        except OSError:
            read_head(self.rfile)  # read what was asked before answering, or the client sees a reset instead of the 502
            self.wfile.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            return
        with upstream:
            reader = upstream.makefile("rb")
            try:
                while self._one(reader, upstream, port):
                    pass
            except (ProxyError, OSError):
                pass  # a broken peer ends this connection only

    def _one(self, reader: BufferedIOBase, upstream: socket.socket, port: int) -> bool:
        """Relay one request and its reply; False when the connection should end."""
        head = read_head(self.rfile)
        if head is None:
            return False
        method, target = (head[0].decode("latin-1").split(" ") + ["", ""])[:2]
        sent = headers_of(head)
        upstream.sendall(_host_fixed(head, port))
        copy_body(self.rfile, framing_of(sent, has_body=first(sent, "content-length") is not None or first(sent, "transfer-encoding") is not None, close_ends_body=False), upstream.sendall)
        keep = (first(sent, "connection") or "").lower() != "close" and b"HTTP/1.0" not in head[0]
        while True:
            reply = read_head(reader)
            if reply is None:
                return False
            status = int(reply[0].split(b" ")[1])
            if not 100 <= status < 200:
                break
            self.wfile.write(b"".join(reply))  # an interim reply (100 Continue) is relayed as it is
        received = headers_of(reply)
        bodyless = method == "HEAD" or status in (204, 304)
        framing = framing_of(received, has_body=not bodyless, close_ends_body=True)
        keep = keep and framing[0] != "close" and (first(received, "connection") or "").lower() != "close"
        rewriter = self._owner().rewriter
        if rewriter is not None and framing[0] != "close" and rewriter.wants(method, target):
            held = bytearray()
            decoded = copy_body(reader, framing, held.extend)
            changed = rewriter.rewrite(target, status, decoded) if status == 200 else None
            if changed is None:
                self.wfile.write(b"".join(reply) + bytes(held))
            else:
                self.wfile.write(_head_with_length(reply, len(changed)) + changed)
        else:
            self.wfile.write(b"".join(reply))
            copy_body(reader, framing, self.wfile.write)
        self.wfile.flush()
        return keep


class _Server(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, listen_port: int, store_port: int, rewriter: Rewriter | None) -> None:
        super().__init__((LOOPBACK, listen_port), _Handler)
        self.store_port = store_port
        self.rewriter = rewriter


class Proxy:
    """`with Proxy(store_port) as proxy: proxy.url`. Serves in a thread of this process; the store port is the only place it ever connects to."""

    def __init__(self, store_port: int, rewriter: Rewriter | None = None, listen_port: int | None = None) -> None:
        refuse_live_port(store_port, "proxy store side")
        port = pick_port() if listen_port is None else listen_port
        refuse_live_port(port, "proxy listening side")
        self.store_port, self.port, self.rewriter = store_port, port, rewriter
        self._server: _Server | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://{LOOPBACK}:{self.port}"

    def start(self) -> Self:
        self._server = _Server(self.port, self.store_port, self.rewriter)
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, name=f"lme-proxy-{self.port}", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        server, self._server = self._server, None
        if server is not None:
            server.shutdown()
            server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=10)
            self._thread = None

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()
