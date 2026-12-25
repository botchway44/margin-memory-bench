"""The hybrid-product arm: the product's own hybrid search, with NO proxy (plan section 4, slice S6 d).

The store runs with `MARGIN_SEARCH=hybrid` and `--embedding-url <the bench's CPU embedding server>` (slice S4's store argument). Its own worker embeds every queued message and page;
`wait_indexed` polls `GET /api/search/hybrid/status` until both queues are empty, the model is ready and something is embedded, and only then does the ask phase start.

Every other arm gets `MARGIN_SEARCH=fts` written explicitly, so a shell that has `MARGIN_SEARCH=hybrid` cannot turn the words-only arms into hybrid ones.

Where the vectors are built: the arm asks a COPY of the memory feed group's fed store, like the proxy arm and the FTS5 arm (askphase.py), so the three arms read byte-identical chats and
summaries. The feed ran with `MARGIN_SEARCH=fts`; the store queues a row per message and page even then (store/README: "the queue is filled even when hybrid search is off"), so
the copy starts with its whole haystack queued and the worker embeds it (backfill) before the first question. The wait is what makes that time visible and bounded.
"""

from __future__ import annotations

import json
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .hybrid import Embedding
from .jsonx import ShapeError, as_dict, get_int, get_str

ARM = "hybrid-product"
SEARCH_ENV = "MARGIN_SEARCH"
STATUS_PATH = "/api/search/hybrid/status"
DEFAULT_TIMEOUT = 600.0  # indexing normally takes 20-30 s (about 170 pieces a second on the CPU); 3600 hid a stuck worker for an hour per attempt (the slice lost two questions that way)
POLL_SECONDS = 2.0
STABLE_POLLS = 2  # a drained queue must be seen on this many polls in a row (a batch taken off the queue and not yet written is not "done")


class ProductIndexError(RuntimeError):
    """The store's index cannot be used: the status body is wrong, or the store runs with hybrid search off."""


class IndexTimeout(ProductIndexError):
    """The index did not drain in time; the message names the last counts."""


@dataclass(frozen=True)
class IndexStatus:
    mode: str
    model: str
    queued_messages: int
    queued_pages: int
    embedded_messages: int
    embedded_pages: int
    waiting: str | None

    @property
    def drained(self) -> bool:
        return (self.mode == "on" and self.model == "ready" and self.waiting is None and self.queued_messages == 0 and self.queued_pages == 0
                and self.embedded_messages + self.embedded_pages > 0)

    def as_record(self) -> dict[str, object]:
        return {"mode": self.mode, "model": self.model, "queued_messages": self.queued_messages, "queued_pages": self.queued_pages,
                "embedded_messages": self.embedded_messages, "embedded_pages": self.embedded_pages, "waiting": self.waiting}

    def text(self) -> str:
        return (f"mode={self.mode}, model={self.model}, queued_messages={self.queued_messages}, queued_pages={self.queued_pages}, "
                f"embedded_messages={self.embedded_messages}, embedded_pages={self.embedded_pages}, waiting={self.waiting}")


def parse_status(raw: object) -> IndexStatus:
    """The seven fields the store's status route returns (store/README.md); anything else is an error, never a guess."""
    try:
        body = as_dict(raw, "hybrid status")
        waiting = body["waiting"]
        if waiting is not None and not isinstance(waiting, str):
            raise ShapeError("waiting is neither null nor a string")
        return IndexStatus(get_str(body, "mode"), get_str(body, "model"), get_int(body, "queued_messages"), get_int(body, "queued_pages"),
                           get_int(body, "embedded_messages"), get_int(body, "embedded_pages"), waiting)
    except (ShapeError, KeyError) as error:
        raise ProductIndexError(f"the hybrid status body is not the seven-field shape: {raw!r} ({error})") from error


def fetch_status(store_url: str, timeout: float = 10.0) -> IndexStatus:
    with urllib.request.urlopen(store_url.rstrip("/") + STATUS_PATH, timeout=timeout) as response:
        return parse_status(json.loads(response.read().decode("utf-8")))


def wait_indexed(store_url: str, timeout: float = DEFAULT_TIMEOUT, poll: float = POLL_SECONDS, fetch: Callable[[str], IndexStatus] = fetch_status,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> IndexStatus:
    """Poll until the store's index is drained (see IndexStatus.drained) on STABLE_POLLS polls in a row. Returns the final status.

    A store that reports `mode` off fails at once (MARGIN_SEARCH was not honoured: the arm would be words-only without saying so). Any other state is waited for until
    `timeout`, then IndexTimeout names the last counts (or the last connection error, for a store that never answered).
    """
    deadline = clock() + timeout
    last: IndexStatus | None = None
    last_error = ""
    steady = 0
    while True:
        try:
            last = fetch(store_url)
        except (OSError, ProductIndexError, ValueError) as error:
            last_error = f"{type(error).__name__}: {error}"
            steady = 0
        else:
            if last.mode == "off":
                raise ProductIndexError(f"the store reports mode=off: {SEARCH_ENV}=hybrid was not honoured, so this arm would be words-only ({last.text()})")
            steady = steady + 1 if last.drained else 0
            if steady >= STABLE_POLLS:
                return last
        if clock() + poll > deadline:
            seen = last.text() if last is not None else f"no status read; last error {last_error}"
            raise IndexTimeout(f"the hybrid index of {store_url} was not drained after {timeout:.0f}s: {seen}")
        sleep(poll)


def search_env(arm: str) -> dict[str, str]:
    """The store's search mode for an arm: hybrid for this arm, words only (fts) for every other."""
    return {SEARCH_ENV: "hybrid" if arm == ARM else "fts"}


def store_extra(arm: str, data_dir: Path, embedding_url: str) -> list[str]:
    """The `margin-cli stack` arguments after `--summary-url`: the data folder, and for this arm the embedding server the store must use (S4's `--embedding-url`)."""
    return ["--data-dir", str(data_dir), *(["--embedding-url", embedding_url] if arm == ARM else [])]


def retrieval_record(embedding: Embedding, status: IndexStatus) -> dict[str, object]:
    """What a result and run.json say about how this arm searched."""
    return {"active": ARM, "arm": ARM, SEARCH_ENV: "hybrid", "proxy": False, "embedding_model": embedding.model, "embedding_file": embedding.file,
            "embedding_sha256": embedding.sha256, "embedding_server_version": embedding.server_version, "index_status": status.as_record()}
