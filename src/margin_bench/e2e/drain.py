"""Wait for the store's background jobs to finish before the feed stack is stopped (features-on feed only).

After the last `ingest` the store may still hold work: page summaries it skipped while an ingest call held the small-model lane, and the summary-tree upgrade thread (a daemon: stopping
the store ends it). `drain` asks for the rest and waits:
  - `POST /api/notebook/summarize {conv}` for each chat until `pending` is 0 (3 pages a call);
  - `POST /api/memory/backfill {conv}` (starts the upgrade of any node still written by code, false when nothing is pending or a pass runs) and `GET /api/memory/tree?conv=`
    until its `working` flag clears and a further backfill starts nothing.
It gives up after `timeout` seconds and says so (`Drained.ok` False): the caller records `drain_timeout`, so an incomplete feed is visible and never a silent pass.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from .jsonx import as_dict

POLL_SECONDS = 2.0
MIN_REQUEST_SECONDS = 900.0  # one summarize call writes up to 3 pages, each with its own model timeout of 120 s in the store
STUCK_ROUNDS = 5  # a page that fails this many rounds in a row with `pending` not shrinking is "stuck": recorded, and the next chat goes on


class DrainError(RuntimeError):
    """The store answered something the drain cannot read."""


class RequestTimeout(DrainError):
    """One request took longer than the request timeout: the work may still be running, so the drain counts it as pending and asks again."""


@dataclass(frozen=True)
class Drained:
    ok: bool
    seconds: float
    summarize_calls: int
    left: list[str] = field(default_factory=list)  # what was still pending when the time ran out, per chat ("<chat>: pages" | "<chat>: tree")
    stuck: list[str] = field(default_factory=list)  # a chat whose pages kept failing with no progress: "<chat>: pages failed (pending N, R rounds)"


def _call(url: str, body: dict[str, object] | None, timeout: float = MIN_REQUEST_SECONDS) -> dict[str, object]:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, headers={"content-type": "application/json"} if data else {}, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return as_dict(json.loads(reply.read()), url)
    except TimeoutError as error:
        raise RequestTimeout(f"{url}: no answer in {timeout:.0f}s") from error
    except (urllib.error.URLError, OSError, ValueError) as error:
        if isinstance(error, urllib.error.URLError) and isinstance(error.reason, TimeoutError):
            raise RequestTimeout(f"{url}: no answer in {timeout:.0f}s") from error
        raise DrainError(f"{url}: {error}") from error


def drain(store_url: str, chats: Sequence[str], timeout: float, poll: float = POLL_SECONDS, sleep: Callable[[float], None] = time.sleep,
          clock: Callable[[], float] = time.monotonic, call: Callable[[str, dict[str, object] | None], dict[str, object]] | None = None) -> Drained:
    started = clock()
    calls = 0
    left: list[str] = []
    stuck: list[str] = []
    if call is None:  # generous: derived from the overall limit, never under 900 s; a request that still times out is "pending", not a failed feed
        limit = max(MIN_REQUEST_SECONDS, timeout)
        call = lambda url, body: _call(url, body, limit)
    for chat in dict.fromkeys(chats):
        pages_done = tree_done = False
        best, flat = None, 0
        while not (pages_done and tree_done):
            if clock() - started > timeout:
                left.append(f"{chat}: " + ("pages" if not pages_done else "tree"))
                break
            if not pages_done:
                try:
                    answer = call(f"{store_url}/api/notebook/summarize", {"conv": chat})
                except RequestTimeout:
                    sleep(poll)
                    continue
                finally:
                    calls += 1
                pending = answer.get("pending")
                if pending == 0 and answer.get("failed") is not True:
                    pages_done = True
                else:
                    if answer.get("failed") is True and isinstance(pending, int):
                        flat = 0 if best is None or pending < best else flat + 1
                        best = pending if best is None else min(best, pending)
                        if flat >= STUCK_ROUNDS:
                            stuck.append(f"{chat}: pages failed (pending {pending}, {flat + 1} rounds)")
                            break
                    sleep(poll)  # a busy lane or a failed page is tried again; pending None means the store skipped (chat model busy or unreachable)
                continue
            try:
                started_pass = call(f"{store_url}/api/memory/backfill", {"conv": chat}).get("started") is True
                working = call(f"{store_url}/api/memory/tree?conv={chat}", None).get("working") is True
            except RequestTimeout:
                sleep(poll)
                continue
            if not started_pass and not working:
                tree_done = True
            else:
                sleep(poll)
    return Drained(not left and not stuck, clock() - started, calls, left, stuck)
