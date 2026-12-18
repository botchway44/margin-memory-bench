"""The transparent proxy (C-434, slice S4): with no re-ranker every request and reply passes byte for byte, and the proxy never touches a live port."""

from __future__ import annotations

import pytest

from margin_bench.e2e.procs import LivePortRefused
from margin_bench.e2e.proxy import Proxy

from .fake_store import FakeStore, exchange

LIVE = (8123, 8124, 6026, 8888)


def request(port: int, method: str, target: str, body: bytes = b"", extra: bytes = b"", last: bool = True) -> bytes:
    head = f"{method} {target} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nx-margin-access: read\r\nAccept: */*\r\n".encode() + extra
    if body:
        head += f"Content-Length: {len(body)}\r\ncontent-type: application/json\r\n".encode()
    if last:
        head += b"Connection: close\r\n"
    return head + b"\r\n" + body


def chunked_request(port: int) -> bytes:
    return (f"POST /api/echo HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n").encode() + b"5;a=b\r\nhello\r\n6\r\n world\r\n0\r\n\r\n"


def cases(port: int) -> dict[str, bytes]:
    return {
        "get-plain": request(port, "GET", "/api/plain?x=1&y=%20z"),
        "post-body": request(port, "POST", "/api/echo", b'{"field": "convId", "op": "in", "value": ["c1"]}'),
        "post-chunked-request": chunked_request(port),
        "chunked-reply-with-trailer": request(port, "GET", "/api/chunked"),
        "status-404": request(port, "GET", "/api/missing"),
        "head": request(port, "HEAD", "/api/head"),
        "odd-headers": request(port, "GET", "/api/plain", extra=b"X-Dup: 1\r\nx-dup: 2\r\nUPPER-Case: Yes\r\n"),
        "keep-alive-pipeline": request(port, "GET", "/api/plain", last=False) + request(port, "POST", "/api/echo", b"second", last=True),
        "notebook-search": request(port, "GET", "/api/notebook?conv=c1&what=search&q=alpha"),
        "messages-search": request(port, "GET", "/api/search/messages?q=alpha&scope=c1&limit=200"),
    }


@pytest.mark.parametrize("name", list(cases(0)))
def test_passthrough_is_byte_identical_and_the_store_sees_equal_requests(name: str) -> None:
    with FakeStore() as direct:
        want = exchange(direct.port, cases(direct.port)[name])
        direct_seen = [s.digest(direct.port) for s in direct.state.seen]
    with FakeStore() as behind, Proxy(behind.port) as proxy:
        got = exchange(proxy.port, cases(proxy.port)[name])
        behind_seen = [s.digest(behind.port) for s in behind.state.seen]
    assert got == want
    assert want != b"" and behind_seen == direct_seen and len(behind_seen) >= 1


def test_the_reply_bytes_are_exactly_what_the_store_sent() -> None:
    """Not only equal to a direct run: the status line, header case and order, chunk size lines with extensions and the trailer are all there."""
    with FakeStore() as store, Proxy(store.port) as proxy:
        got = exchange(proxy.port, request(proxy.port, "GET", "/api/chunked"))
    assert got.startswith(b"HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ntransfer-encoding: chunked\r\nx-odd: a\r\nX-Odd: b\r\n\r\n")
    assert got.endswith(b"6;ext=1\r\nalpha \r\n4;ext=1\r\nbeta\r\n6;ext=1\r\n gamma\r\n0\r\nx-trailer: t\r\n\r\n")


def test_the_store_sees_its_own_host_not_the_proxys() -> None:
    with FakeStore() as store, Proxy(store.port) as proxy:
        exchange(proxy.port, request(proxy.port, "GET", "/api/plain"))
        assert f"Host: 127.0.0.1:{store.port}\r\n".encode() in store.state.seen[0].head


def test_an_unreachable_store_gives_502_and_does_not_hang() -> None:
    with FakeStore() as store:
        dead = store.port
    with Proxy(dead) as proxy:
        assert exchange(proxy.port, request(proxy.port, "GET", "/api/plain")).startswith(b"HTTP/1.1 502")


@pytest.mark.parametrize("port", LIVE)
def test_a_live_port_is_refused_on_both_sides(port: int) -> None:
    with pytest.raises(LivePortRefused):
        Proxy(port)
    with FakeStore() as store, pytest.raises(LivePortRefused):
        Proxy(store.port, listen_port=port)
