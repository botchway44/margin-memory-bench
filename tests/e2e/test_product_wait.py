"""The hybrid-product arm waits for the store's own index (`GET /api/search/hybrid/status`) before the first question. Offline: scripted status bodies, a fake clock, and one
real loopback HTTP server for the fetch itself."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import ClassVar

import pytest

from margin_bench.e2e import product
from margin_bench.e2e.product import IndexStatus, IndexTimeout


def body(mq: int = 0, pq: int = 0, mode: str = "on", model: str = "ready", em: int = 40, ep: int = 6, waiting: str | None = None) -> dict[str, object]:
    return {"mode": mode, "model": model, "queued_messages": mq, "queued_pages": pq, "embedded_messages": em, "embedded_pages": ep, "waiting": waiting}


class Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def scripted(bodies: list[dict[str, object]]) -> tuple[Callable[[str], IndexStatus], list[str]]:
    """A fetcher that returns the bodies in order (the last one forever) and records the URLs it was asked for."""
    asked: list[str] = []

    def fetch(url: str) -> IndexStatus:
        asked.append(url)
        return product.parse_status(bodies[min(len(asked) - 1, len(bodies) - 1)])

    return fetch, asked


def wait(bodies: list[dict[str, object]], timeout: float = 100.0) -> tuple[IndexStatus, list[str], Clock]:
    fetch, asked = scripted(bodies)
    clock = Clock()
    status = product.wait_indexed("http://127.0.0.1:1", timeout=timeout, poll=2.0, fetch=fetch, sleep=clock.sleep, clock=clock.time)
    return status, asked, clock


def test_it_polls_until_both_queues_are_empty_and_returns_the_final_counts() -> None:
    status, asked, _ = wait([body(mq=30, pq=3, em=10, ep=0), body(mq=9, pq=0, em=31, ep=3), body(), body()])
    assert (status.queued_messages, status.queued_pages, status.embedded_messages, status.embedded_pages) == (0, 0, 40, 6)
    assert len(asked) == 4  # it did not stop at the first poll, nor at the first empty one


def test_one_empty_poll_is_not_enough_it_must_stay_empty() -> None:
    _, asked, _ = wait([body(mq=5), body(), body(mq=2), body(), body()])
    assert len(asked) == 5  # the empty poll at 2 was followed by work again: the wait went on


def test_a_queue_that_never_drains_times_out_and_the_error_names_the_counts() -> None:
    fetch, _ = scripted([body(mq=7, pq=2)])
    clock = Clock()
    with pytest.raises(IndexTimeout) as raised:
        product.wait_indexed("http://127.0.0.1:1", timeout=10.0, poll=2.0, fetch=fetch, sleep=clock.sleep, clock=clock.time)
    text = str(raised.value)
    assert "queued_messages=7" in text and "queued_pages=2" in text and "10" in text
    assert 8.0 <= clock.now <= 10.0  # it gave up at the timeout, not long before and not long after


def test_a_model_that_is_not_ready_is_not_a_drained_queue() -> None:
    with pytest.raises(IndexTimeout) as raised:
        wait([body(model="missing", em=0, ep=0)], timeout=6.0)
    assert "model=missing" in str(raised.value)
    with pytest.raises(IndexTimeout) as starting:
        wait([body(model="starting")], timeout=6.0)
    assert "model=starting" in str(starting.value)


def test_a_worker_that_waits_for_another_reason_is_named() -> None:
    with pytest.raises(IndexTimeout) as raised:
        wait([body(waiting="private-list-unknown")], timeout=6.0)
    assert "private-list-unknown" in str(raised.value)


def test_an_off_store_fails_at_once_because_the_environment_was_not_honoured() -> None:
    fetch, asked = scripted([body(mode="off")])
    clock = Clock()
    with pytest.raises(product.ProductIndexError) as raised:
        product.wait_indexed("http://127.0.0.1:1", timeout=100.0, poll=2.0, fetch=fetch, sleep=clock.sleep, clock=clock.time)
    assert "mode=off" in str(raised.value) and "MARGIN_SEARCH" in str(raised.value) and len(asked) == 1 and clock.sleeps == []


def test_an_empty_index_with_nothing_embedded_is_not_done() -> None:
    with pytest.raises(IndexTimeout) as raised:
        wait([body(em=0, ep=0)], timeout=6.0)
    assert "embedded_messages=0" in str(raised.value)


def test_a_store_that_does_not_answer_yet_is_waited_for_and_the_last_error_is_named() -> None:
    calls: list[int] = []

    def fetch(_url: str) -> IndexStatus:
        calls.append(1)
        if len(calls) < 3:
            raise OSError("connection refused")
        return product.parse_status(body())

    clock = Clock()
    status = product.wait_indexed("http://127.0.0.1:1", timeout=100.0, poll=2.0, fetch=fetch, sleep=clock.sleep, clock=clock.time)
    assert status.drained and len(calls) >= 4
    with pytest.raises(IndexTimeout) as raised:
        product.wait_indexed("http://127.0.0.1:1", timeout=6.0, poll=2.0, fetch=lambda _u: (_ for _ in ()).throw(OSError("connection refused")), sleep=clock.sleep, clock=clock.time)
    assert "connection refused" in str(raised.value)


def test_the_status_body_must_have_the_seven_fields() -> None:
    with pytest.raises(product.ProductIndexError):
        product.parse_status({"mode": "on"})
    parsed = product.parse_status(body(mq=1))
    assert parsed.as_record() == {"mode": "on", "model": "ready", "queued_messages": 1, "queued_pages": 0, "embedded_messages": 40, "embedded_pages": 6, "waiting": None}


class _Status(BaseHTTPRequestHandler):
    seen: ClassVar[list[str]] = []

    def do_GET(self) -> None:
        type(self).seen.append(self.path)
        data = json.dumps(body(mq=3)).encode()
        self.send_response(200)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:
        return None


def test_fetch_status_reads_the_store_route_over_http() -> None:
    server = HTTPServer(("127.0.0.1", 0), _Status)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        got = product.fetch_status(f"http://127.0.0.1:{server.server_port}")
    finally:
        server.shutdown()
        server.server_close()
    assert _Status.seen == ["/api/search/hybrid/status"] and got.queued_messages == 3


def test_the_default_wait_for_the_index_is_ten_minutes_not_an_hour() -> None:
    """A stuck worker must show up in minutes: indexing takes 20-30 s, and the slice lost two questions to 3600 s waits."""
    import inspect

    assert product.DEFAULT_TIMEOUT == 600.0
    assert inspect.signature(product.wait_indexed).parameters["timeout"].default == 600.0
