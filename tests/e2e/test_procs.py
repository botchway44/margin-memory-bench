"""The process manager and the live-port guard (C-434, slice S1): nothing here may reach the owner's Margin (8123, 8124, 6026, 8888), and every child is
stopped by the PID the manager started."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

from margin_bench.e2e import procs
from margin_bench.e2e.procs import LivePortRefused, ProcessManager, pid_exists, refuse_live_argv

LIVE = (8123, 8124, 6026, 8888)


@pytest.mark.parametrize("port", LIVE)
def test_a_url_with_a_live_port_is_refused(port: int) -> None:
    for url in (f"http://127.0.0.1:{port}", f"http://localhost:{port}/v1", f"http://0.0.0.0:{port}"):
        with pytest.raises(LivePortRefused):
            refuse_live_argv(["node", "bin.js", "ask", "--model", url])


@pytest.mark.parametrize("port", LIVE)
def test_a_port_flag_with_a_live_port_is_refused(port: int) -> None:
    with pytest.raises(LivePortRefused):
        refuse_live_argv(["llama-server", "--port", str(port)])
    with pytest.raises(LivePortRefused):
        refuse_live_argv([f"--port={port}"])


def test_other_ports_pass() -> None:
    refuse_live_argv(["llama-server", "--port", "8125", "--model", "http://127.0.0.1:53000"])


def test_free_ports_are_never_a_live_port(monkeypatch: pytest.MonkeyPatch) -> None:
    assert all(procs.pick_port() not in LIVE for _ in range(200))
    monkeypatch.setattr(procs, "free_port", lambda: 8124)  # if the lower layer ever handed one out, pick_port still refuses it
    with pytest.raises(LivePortRefused):
        procs.pick_port()


def test_a_refused_command_line_starts_nothing(tmp_path: Path) -> None:
    with ProcessManager(tmp_path) as manager:
        with pytest.raises(LivePortRefused):
            manager.start("bad", [sys.executable, "-c", "pass", "--url", "http://127.0.0.1:8123"])
        with pytest.raises(LivePortRefused):
            manager.spawn_piped("bad2", [sys.executable, "-c", "pass", "--port", "6026"])
        assert manager.children == [] and manager.stopped_pids == []


def test_every_child_is_stopped_by_pid_and_its_helpers_with_it(tmp_path: Path) -> None:
    code = "import subprocess,sys,time; subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); time.sleep(60)"
    manager = ProcessManager(tmp_path)
    child = manager.start("sleeper", [sys.executable, "-c", code])
    time.sleep(0.5)
    pid = child.pid
    assert pid_exists(pid)
    manager.close()
    assert manager.stopped_pids == [pid] and not pid_exists(pid)
    assert manager.children == []
    with pytest.raises(ProcessLookupError):  # the helper it started was in the same group and is gone too
        os.killpg(pid, 0)


def test_pids_json_lists_the_live_children_for_manual_cleanup(tmp_path: Path) -> None:
    import json

    manager = ProcessManager(tmp_path)
    child = manager.start("sleeper", [sys.executable, "-c", "import time; time.sleep(60)"])
    listed = json.loads((tmp_path / "pids.json").read_text(encoding="utf-8"))
    assert [(e["pid"], e["name"]) for e in listed] == [(child.pid, "sleeper")] and "time.sleep" in listed[0]["argv"][-1]
    manager.stop(child)
    assert json.loads((tmp_path / "pids.json").read_text(encoding="utf-8")) == []


def test_sighup_stops_the_children_like_sigterm(tmp_path: Path) -> None:
    """A closed terminal sends SIGHUP: the run must stop its servers on the way out, not leave them for the owner to find."""
    import signal
    import subprocess

    script = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "from margin_bench.e2e import run\n"
        "from margin_bench.e2e.procs import ProcessManager\n"
        "run.install_signal_handlers()\n"
        "with ProcessManager(Path(sys.argv[1])) as m:\n"
        "    child = m.start('sleeper', [sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "    print(child.pid, flush=True)\n"
        "    time.sleep(60)\n"
    )
    runner = subprocess.Popen([sys.executable, "-c", script, str(tmp_path)], stdout=subprocess.PIPE, text=True)
    assert runner.stdout is not None
    pid = int(runner.stdout.readline())
    assert pid_exists(pid)
    runner.send_signal(signal.SIGHUP)
    runner.wait(timeout=30)
    deadline = time.monotonic() + 10
    while pid_exists(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not pid_exists(pid)
