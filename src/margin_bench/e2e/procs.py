"""Child processes for the adapter: free ports that are never the owner's, a refusal for live ports in any command line, start and stop by PID.

Nothing here is ever stopped by name (no pkill): `ProcessManager` stops only the processes it started, each in its own process group so the helpers a
child starts (`uv`, then python) go with it. Every start checks the command line first and refuses 8123, 8124, 6026 and 8888.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import Self

from margin_bench.retrieval.llama import RESERVED_PORTS, free_port

from .results import atomic_write

LIVE_PORTS = RESERVED_PORTS  # 8123 model and page, 8124 chat store, 6026 trace viewer, 8888 the local browser's page


class LivePortRefused(RuntimeError):
    """A command line named a port of the owner's live Margin."""


def refuse_live_port(port: int, what: str) -> None:
    if port in LIVE_PORTS:
        raise LivePortRefused(f"{what}: port {port} belongs to the owner's live Margin; this run never uses it")


_URL_PORT = re.compile(r"(?:127\.0\.0\.1|localhost|0\.0\.0\.0|\[::1\]):(\d+)")


def refuse_live_argv(argv: Sequence[str]) -> None:
    """Refuse a command line that names a live port in a URL, or after `--port`/`--ctx-port`. Checked before every child is started."""
    for index, word in enumerate(argv):
        for found in _URL_PORT.finditer(word):
            refuse_live_port(int(found.group(1)), f"argument {word!r}")
        if word in ("--port", "--ctx-port") and index + 1 < len(argv) and argv[index + 1].isdigit():
            refuse_live_port(int(argv[index + 1]), word)
        if word.startswith("--port=") and word[7:].isdigit():
            refuse_live_port(int(word[7:]), word)


def pick_port() -> int:
    """A free local port that is not a live one (`free_port` already skips them; the guard is repeated so a change there cannot open the gap)."""
    port = free_port()
    refuse_live_port(port, "free port")
    return port


def wait_http(url: str, timeout: float, alive: Callable[[], bool]) -> None:
    """Wait until GET url answers 200; fail at once when the process is gone, and at the end of the time."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            pass
        if not alive():
            raise RuntimeError(f"the process exited before {url} answered")
        if time.monotonic() > deadline:
            raise TimeoutError(f"{url} did not answer within {timeout:.0f}s")
        time.sleep(0.1)


class Managed:
    def __init__(self, name: str, process: subprocess.Popen[bytes], argv: list[str] | None = None) -> None:
        self.name = name
        self.argv = argv or []
        self.process = process
        self.pid = process.pid

    def alive(self) -> bool:
        return self.process.poll() is None


def pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class ProcessManager:
    """Starts children and stops every one of them, by the PID it got, in `close()` (also when used as a context manager)."""

    def __init__(self, log_dir: Path) -> None:
        self.log_dir = log_dir
        log_dir.mkdir(parents=True, exist_ok=True)
        self.children: list[Managed] = []
        self.stopped_pids: list[int] = []

    def start(self, name: str, argv: Sequence[str], env: Mapping[str, str] | None = None, cwd: Path | None = None) -> Managed:
        refuse_live_argv(argv)
        log = open(self.log_dir / f"{name}.log", "ab")  # noqa: SIM115 (kept open for the child; closed in stop)
        try:
            process = subprocess.Popen(
                list(argv), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=dict(env) if env is not None else None,
                cwd=cwd, start_new_session=True,
            )
        finally:
            log.close()
        return self._add(Managed(name, process, list(argv)))

    def _add(self, child: Managed) -> Managed:
        self.children.append(child)
        self._write_pids()
        return child

    def _write_pids(self) -> None:
        """`pids.json` in the log folder lists the live children (pid, name, command line), so a leftover can be cleaned by hand, by PID, if the run is killed hard."""
        rows = [{"pid": c.pid, "name": c.name, "argv": c.argv} for c in self.children]
        atomic_write(self.log_dir / "pids.json", json.dumps(rows, indent=1))

    def spawn_piped(self, name: str, argv: Sequence[str], env: Mapping[str, str] | None = None, cwd: Path | None = None) -> Managed:
        """Like `start`, but stdout is a pipe the caller reads (the `stack` command prints its URL there); stderr goes to the log."""
        refuse_live_argv(argv)
        log = open(self.log_dir / f"{name}.err.log", "ab")  # noqa: SIM115
        try:
            process = subprocess.Popen(
                list(argv), stdout=subprocess.PIPE, stderr=log, stdin=subprocess.DEVNULL, env=dict(env) if env is not None else None,
                cwd=cwd, start_new_session=True,
            )
        finally:
            log.close()
        return self._add(Managed(name, process, list(argv)))

    def stop(self, child: Managed, grace: float = 8.0) -> None:
        """SIGTERM the child's process group (the child is its leader), wait, then SIGKILL the group; reap the child; never touches another PID."""
        pid = child.pid
        if child.alive():
            self._signal_group(pid, signal.SIGTERM)
            try:
                child.process.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                self._signal_group(pid, signal.SIGKILL)
                child.process.wait(timeout=grace)
        self._signal_group(pid, signal.SIGKILL)  # stragglers of the group (the leader is gone, the group id is still ours)
        if child.process.stdout is not None:
            child.process.stdout.close()
        self.stopped_pids.append(pid)
        if child in self.children:
            self.children.remove(child)
        self._write_pids()

    @staticmethod
    def _signal_group(pid: int, sig: signal.Signals) -> None:
        try:
            os.killpg(pid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    def close(self) -> None:
        for child in list(reversed(self.children)):
            self.stop(child)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, _t: type[BaseException] | None, _e: BaseException | None, _tb: TracebackType | None) -> None:
        self.close()
