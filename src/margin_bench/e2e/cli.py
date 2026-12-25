"""Run margin-cli as a subprocess and read its JSON-line events (docs/plans/longmemeval-adapter.md section 2a).

Every command goes through `ProcessManager`, so its command line is checked for live ports first and it is stopped by PID if it hangs. A line of stdout
that is not a JSON object is an error, never skipped. The exit code is kept: 0 done, 1 failed, 2 usage, 4 refused, 5 finished but a compaction failed.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .jsonx import ShapeError, as_dict, get_int, get_str
from .procs import Managed, ProcessManager

Event = dict[str, object]
TEMPERATURE_SEED = 20261217
THRESHOLD = 0.7


class CliOutputError(RuntimeError):
    """margin-cli printed something that is not a JSON event."""


class CliTimeout(RuntimeError):
    pass


def parse_events(text: str) -> list[Event]:
    events: list[Event] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            events.append(as_dict(json.loads(line), f"line {number}"))
        except (json.JSONDecodeError, ShapeError) as error:
            raise CliOutputError(f"stdout line {number} is not a JSON event: {line[:120]!r}") from error
    return events


@dataclass(frozen=True)
class CliRun:
    command: str
    argv: tuple[str, ...]
    exit_code: int
    events: tuple[Event, ...]
    stderr: str
    ms: int

    def of_kind(self, kind: str) -> list[Event]:
        return [e for e in self.events if e.get("event") == kind]

    def run_start(self) -> Event | None:
        found = self.of_kind("run_start")
        return found[0] if found else None


@dataclass
class MarginCli:
    """`node <bin.js> <command> ...`; `env` is added to a copy of the environment (TZ=UTC always)."""

    bin: Path
    procs: ProcessManager
    node: str = "node"
    cwd: Path | None = None
    env: dict[str, str] = field(default_factory=dict)
    timeout: float = 3600.0

    def _environment(self) -> dict[str, str]:
        base = dict(os.environ)
        base.update(self.env)
        base["TZ"] = "UTC"  # the CLI reads --date in local time (cli/run-options.ts)
        return base

    def run(self, command: str, args: Sequence[str], timeout: float | None = None) -> CliRun:
        argv = [self.node, str(self.bin), command, *args]
        started = time.monotonic()
        err_path = self.procs.log_dir / f"cli-{command}.err.log"
        seen = err_path.stat().st_size if err_path.is_file() else 0  # the log is shared by every run of this command: this run's stderr is what is written after `seen`
        child = self.procs.spawn_piped(f"cli-{command}", argv, env=self._environment(), cwd=self.cwd)
        out = child.process.stdout
        assert out is not None
        chunks: list[bytes] = []
        reader = threading.Thread(target=lambda: chunks.append(out.read()), daemon=True)
        reader.start()
        try:
            child.process.wait(timeout=timeout or self.timeout)
        except subprocess.TimeoutExpired as error:
            self.procs.stop(child)
            raise CliTimeout(f"margin-cli {command} did not finish in {timeout or self.timeout:.0f}s") from error
        reader.join(timeout=10)
        code = child.process.returncode
        self.procs.stop(child)  # reaps and sweeps the group
        events = parse_events(b"".join(chunks).decode("utf-8", errors="replace"))
        stderr = err_path.read_bytes()[seen:].decode("utf-8", errors="replace")[-4000:] if err_path.is_file() else ""
        return CliRun(command, tuple(argv), code, tuple(events), stderr, int((time.monotonic() - started) * 1000))

    def start_stack(self, summary_url: str, model_url: str | None, repo: Path | None = None, extra: Sequence[str] = (), background_jobs: bool = False) -> StackHandle:
        """`margin-cli stack`: a throwaway store on a free port; its first stdout line is the `info` event with the URL. Stopped by PID (SIGTERM makes it clean up)."""
        # `--background-jobs off`: the store skips page summaries, tree upgrades and the pin observer. Without it the pin observer waits 20 s for an idle chat model before
        # every long user turn (a quiet store with no chat model is never idle), which made one 16K feed take about two hours. The code-rule pins and the embedding backfill are unchanged.
        # `background_jobs=True` (the features-on feed only) needs `model_url` to answer the idle probe (`idle_chat.py`); the ask phase never passes it.
        args = ["stack", "--summary-url", summary_url, "--background-jobs", "on" if background_jobs else "off", *extra]
        if model_url:
            args += ["--model", model_url]
        if repo is not None:
            args += ["--repo", str(repo)]
        argv = [self.node, str(self.bin), *args]
        child = self.procs.spawn_piped("cli-stack", argv, env=self._environment(), cwd=self.cwd)
        out = child.process.stdout
        assert out is not None
        deadline = time.monotonic() + 120
        line = b""

        def read_line() -> None:
            nonlocal line
            line = out.readline()

        reader = threading.Thread(target=read_line, daemon=True)
        reader.start()
        reader.join(timeout=max(1.0, deadline - time.monotonic()))
        if not line:
            self.procs.stop(child)
            raise CliTimeout("margin-cli stack printed no URL (see cli-stack.err.log)")
        info = as_dict(json.loads(line), "stack info")
        data = as_dict(info.get("data"), "stack info data")
        return StackHandle(child.pid, get_str(data, "url"), get_str(data, "dataDir"), get_int(data, "pid"), child, tuple(argv))

    def stop_stack(self, handle: StackHandle) -> None:
        self.procs.stop(handle.managed)


@dataclass(frozen=True)
class StackHandle:
    pid: int  # the margin-cli process
    url: str
    data_dir: str
    store_pid: int
    managed: Managed
    argv: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.url:
            raise CliOutputError("the stack's info event has no url")
