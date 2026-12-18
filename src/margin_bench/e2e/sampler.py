"""The memory sampler: the chat server's resident memory and the machine's swap, written into `run.json` under `memory.<window>`.

At the start of each window (once its servers are up) and again after every question, `Sampler` reads the chat server's resident set (`ps -o rss=`) and the swap in use, and
keeps the peak resident size seen. The readers are module functions the tests replace, so no process is read in an offline test.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from datetime import UTC, datetime

from . import memcheck
from .results import ResultStore


def read_rss(pid: int) -> int:
    """Resident set size of `pid` in bytes (`ps` reports kilobytes); 0 when the process is gone."""
    try:
        done = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, check=False)
    except OSError:
        return 0  # no `ps`: a reading that cannot be taken must never end a run
    text = done.stdout.strip()
    return int(text) * 1024 if text.isdigit() else 0


def read_swap() -> int | str:
    """Swap in use in bytes, or "unavailable" when the machine cannot be read (a sampler never ends a run)."""
    try:
        return memcheck.read_memory().swap_used
    except memcheck.MemoryRefused:
        return "unavailable"


class Sampler:
    def __init__(self, store: ResultStore, rss: Callable[[int], int] | None = None, swap: Callable[[], int | str] | None = None) -> None:
        self.store = store
        self.rss, self.swap = rss or read_rss, swap or read_swap
        self.peak: dict[int, int] = {}

    def _now(self, window: int, pid: int) -> dict[str, object]:
        rss = self.rss(pid)
        self.peak[window] = max(self.peak.get(window, 0), rss)
        return {"chat_rss_bytes": rss, "swap_used_bytes": self.swap(), "timestamp": datetime.now(UTC).isoformat(timespec="seconds")}

    def window_start(self, window: int, chat_pid: int) -> None:
        """Called once the window's servers are up: the first reading."""
        self.store.update_run(["memory", str(window)], {"start": self._now(window, chat_pid), "peak_chat_rss_bytes": self.peak[window]})

    def after_question(self, window: int, chat_pid: int) -> None:
        """Called after each question: keeps the peak resident size of the window and the latest swap."""
        latest = self._now(window, chat_pid)
        self.store.update_run(["memory", str(window), "latest"], latest)
        self.store.update_run(["memory", str(window), "peak_chat_rss_bytes"], self.peak[window])
