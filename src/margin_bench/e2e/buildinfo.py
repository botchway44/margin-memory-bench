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


def _counts(relative: Path) -> bool:
    """A file belongs in a tree hash unless a part of its path is a dotfile or dot-folder (.DS_Store, .git), a bytecode cache or node_modules."""
    return not any(part.startswith(".") or part in ("__pycache__", "node_modules") for part in relative.parts)


def tree_sha256(folder: Path) -> str:
    """One hash for a folder: every file's relative path and content hash, in sorted order ('absent' when the folder does not exist)."""
    if not folder.is_dir():
        return "absent"
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and _counts(p.relative_to(folder))):
        digest.update(f"{path.relative_to(folder).as_posix()}\0{file_sha256(path)}\n".encode())
    return digest.hexdigest()


def bench_source(root: Path = PACKAGE_ROOT) -> dict[str, object]:
    """What the benchmark code IS, for the config hash: the hash of its source tree and of uv.lock. A docs commit or a notes file elsewhere in the checkout does not change either,
    so a multi-day run can resume after one; a change to the code that runs does."""
    lock = root / "uv.lock"
    return {"bench_src_sha256": tree_sha256(root / "src" / "margin_bench"), "uv_lock_sha256": file_sha256(lock) if lock.is_file() else "absent"}


def bench_git(root: Path = PACKAGE_ROOT, runner: Runner = run_text) -> dict[str, object]:
    """The benchmark checkout's commit and whether it has uncommitted changes (`git status --porcelain` not empty): a NOTE in run.json, not part of the hash. 'unknown' and None outside git."""
    commit = runner(["git", "-C", str(root), "rev-parse", "HEAD"])
    if not commit:
        return {"bench_commit": "unknown", "bench_dirty": None}
    porcelain = runner(["git", "-C", str(root), "status", "--porcelain"])
    return {"bench_commit": commit, "bench_dirty": bool(porcelain)}


def margin_state(checkout: Path | None, runner: Runner = run_text) -> dict[str, object]:
    """Whether the Margin checkout has uncommitted changes. `margin-cli stack` runs the Python store (the retrieval system under test) from source in `<checkout>/store`, so a dirty
    checkout is not the commit the run records. None when there is no checkout or it is not a git checkout."""
    if checkout is None or not runner(["git", "-C", str(checkout), "rev-parse", "HEAD"]):
        return {"margin_dirty": None}
    return {"margin_dirty": bool(runner(["git", "-C", str(checkout), "status", "--porcelain"]))}


class BuildLayoutError(RuntimeError):
    """The CLI is not at `<checkout>/ui/apps/margin-cli/dist/bin.js` with the agent-core and harness libraries next to it: the dist hashes would silently say 'absent'."""


def check_layout(cli: Path) -> Path:
    """For a real run: the `ui/` folder above the CLI, or BuildLayoutError."""
    parents = cli.resolve().parents
    ui = parents[3] if len(parents) > 3 else None
    if ui is None or cli.name != "bin.js" or ui.name != "ui" or not (ui / "lib" / "agent-core" / "dist").is_dir() or not (ui / "lib" / "harness" / "dist").is_dir():
        raise BuildLayoutError(f"{cli} is not <margin checkout>/ui/apps/margin-cli/dist/bin.js with built ui/lib/agent-core and ui/lib/harness: build Margin first (npm run build:all in the three folders)")
    return ui


def max_turns(cli: Path) -> int | None:
    """The turn limit the CLI applies when the run does not pass --max-turns: `DEFAULT_MAX_TURNS` in the built `dist/cli.js` (the bench never passes the flag)."""
    source = cli.parent / "cli.js"
    if not source.is_file():
        return None
    found = MAX_TURNS.search(source.read_text(encoding="utf-8", errors="replace"))
    return int(found.group(1)) if found else None


def cli_build(cli: Path, node: str = "node", runner: Runner = run_text) -> dict[str, object]:
    """sha256 of `dist/bin.js` and of the dist trees (margin-cli, agent-core, harness), the Node version and the default max turns."""
    parents = cli.resolve().parents
    ui = parents[3] if len(parents) > 3 else cli.resolve().parent  # <checkout>/ui/apps/margin-cli/dist/bin.js; a real run has been through check_layout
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
