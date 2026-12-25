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


class DrainError(RuntimeError):
    """The store answered something the drain cannot read."""


@dataclass(frozen=True)
class Drained:
    ok: bool
    seconds: float
    summarize_calls: int
    left: list[str] = field(default_factory=list)  # what was still pending at the end, per chat ("<chat>: pages" | "<chat>: tree")


def _call(url: str, body: dict[str, object] | None) -> dict[str, object]:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, headers={"content-type": "application/json"} if data else {}, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(request, timeout=120) as reply:
            return as_dict(json.loads(reply.read()), url)
    except (urllib.error.URLError, OSError, ValueError) as error:
        raise DrainError(f"{url}: {error}") from error


def drain(store_url: str, chats: Sequence[str], timeout: float, poll: float = POLL_SECONDS, sleep: Callable[[float], None] = time.sleep,
          clock: Callable[[], float] = time.monotonic, call: Callable[[str, dict[str, object] | None], dict[str, object]] = _call) -> Drained:
    started = clock()
    calls = 0
    left: list[str] = []
    for chat in dict.fromkeys(chats):
        pages_done = tree_done = False
        while not (pages_done and tree_done):
            if clock() - started > timeout:
                left.append(f"{chat}: " + ("pages" if not pages_done else "tree"))
                break
            if not pages_done:
                answer = call(f"{store_url}/api/notebook/summarize", {"conv": chat})
                calls += 1
                if answer.get("pending") == 0 and answer.get("failed") is not True:
                    pages_done = True
                else:
                    sleep(poll)  # a busy lane or a failed page is tried again; pending None means the store skipped (chat model busy or unreachable)
                continue
            started_pass = call(f"{store_url}/api/memory/backfill", {"conv": chat}).get("started") is True
            working = call(f"{store_url}/api/memory/tree?conv={chat}", None).get("working") is True
            if not started_pass and not working:
                tree_done = True
            else:
                sleep(poll)
    return Drained(not left, clock() - started, calls, left)
