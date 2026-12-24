"""What the run was BUILT from, recorded in the config (so in the config hash: a resume after the benchmark or the Margin build changed is refused) and in run.json's notes.

The config hash used to cover only the Margin checkout's HEAD commit; a dirty checkout, a rebuilt `dist/`, another Node, a pulled benchmark or another embedding model were all
accepted silently on a resume. Standard library only; every command goes through a `Runner` so the tests need no git, node or macOS.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

from .jsonx import ShapeError

Runner = Callable[[Sequence[str]], str]
PACKAGE_ROOT = Path(__file__).resolve().parents[3]  # the benchmark checkout: src/margin_bench/e2e/buildinfo.py is three folders down
MAX_TURNS = re.compile(r"DEFAULT_MAX_TURNS\s*=\s*(\d+)")
CLI_DIST_DIRS = ("ui/lib/agent-core/dist", "ui/lib/harness/dist")  # built next to the CLI's own dist/ in a Margin checkout


def run_text(cmd: Sequence[str]) -> str:
    try:
        done = subprocess.run(list(cmd), capture_output=True, text=True, check=False, timeout=60, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""  # stdout only: a verbose tool must not put its noise in the config hash


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_sha256(folder: Path) -> str:
    """One hash for a folder: every file's relative path and content hash, in sorted order ('absent' when the folder does not exist)."""
    if not folder.is_dir():
        return "absent"
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts and "node_modules" not in p.parts):
        digest.update(f"{path.relative_to(folder).as_posix()}\0{file_sha256(path)}\n".encode())
    return digest.hexdigest()


def bench_state(root: Path = PACKAGE_ROOT, runner: Runner = run_text) -> dict[str, object]:
    """The benchmark checkout's commit and whether it has uncommitted changes (`git status --porcelain` not empty). 'unknown' and None outside a git checkout."""
    commit = runner(["git", "-C", str(root), "rev-parse", "HEAD"])
    if not commit:
        return {"bench_commit": "unknown", "bench_dirty": None}
    porcelain = runner(["git", "-C", str(root), "status", "--porcelain"])
    return {"bench_commit": commit, "bench_dirty": bool(porcelain)}


def max_turns(cli: Path) -> int | None:
    """The turn limit the CLI applies when the run does not pass --max-turns: `DEFAULT_MAX_TURNS` in the built `dist/cli.js` (the bench never passes the flag)."""
    source = cli.parent / "cli.js"
    if not source.is_file():
        return None
    found = MAX_TURNS.search(source.read_text(encoding="utf-8", errors="replace"))
    return int(found.group(1)) if found else None


def cli_build(cli: Path, node: str = "node", runner: Runner = run_text) -> dict[str, object]:
    """sha256 of `dist/bin.js` and of the dist trees (margin-cli, agent-core, harness), the Node version and the default max turns."""
    ui = cli.resolve().parents[3]  # <checkout>/ui/apps/margin-cli/dist/bin.js
    return {
        "cli_bin_sha256": file_sha256(cli) if cli.is_file() else "absent",
        "cli_dist_sha256": tree_sha256(cli.parent),
        "agent_core_dist_sha256": tree_sha256(ui / "lib" / "agent-core" / "dist"),
        "harness_dist_sha256": tree_sha256(ui / "lib" / "harness" / "dist"),
        "node": runner([node, "-v"]) or "unknown",
        "max_turns": max_turns(cli),
    }


def machine_notes(runner: Runner = run_text) -> dict[str, str]:
    """For run.json's notes, not the hash (they change with a reboot or an update, and a resume is still the same run)."""
    return {"macos": runner(["sw_vers", "-productVersion"]) or "unknown", "iogpu_wired_limit_mb": runner(["sysctl", "-n", "iogpu.wired_limit_mb"]) or "unknown"}


def request_fields(first_request: Path) -> dict[str, object]:
    """Every top-level field of the first dumped request except the messages and the tools: the effective sampling, thinking and reasoning settings the server was sent."""
    try:
        body: object = json.loads(first_request.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ShapeError(f"{first_request}: not a request dump ({error})") from error
    if not isinstance(body, dict):
        raise ShapeError(f"{first_request}: a request dump must be a JSON object")
    return {k: v for k, v in sorted(body.items()) if k not in ("messages", "tools")}


def first_request(dump: Path) -> Path | None:
    """The first request file of a `--dump-requests` folder, or None when nothing was dumped."""
    files = sorted(dump.glob("request-*.json")) if dump.is_dir() else []
    return files[0] if files else None
