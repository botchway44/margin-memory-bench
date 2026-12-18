"""The one place this repository touches Margin's code.

Margin is a separate (public) repository. This benchmark never copies its code; it reads a checkout you point it at:

    MARGIN_REPO   a Margin checkout (the folder that holds `store/` and `ui/`), or the option `--margin-repo` where a command has one.
                  Needed by the FTS5 retrieval arms (`chatstore.fts_files.FileIndex`) and by the tests that import Margin's store code.
    MARGIN_CLI    the built command line, `<margin checkout>/ui/apps/margin-cli/dist/bin.js`. Needed by the end-to-end adapter and its stack tests.

Every results file records the Margin commit (`git -C $MARGIN_REPO rev-parse HEAD`) and the `margin-cli` version, see `provenance`.
Nothing here is needed by the offline tests that do not touch Margin: they run on a clean clone with `uv sync` and `uv run pytest`.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Protocol

REPO_ENV = "MARGIN_REPO"
CLI_ENV = "MARGIN_CLI"
STORE_SRC = ("store", "src")  # where `chatstore` lives inside a Margin checkout


class MarginMissing(RuntimeError):
    """A Margin checkout (or the built CLI) is needed and was not given, or is not what it should be."""


class FileIndexLike(Protocol):
    """The part of Margin's `chatstore.fts_files.FileIndex` the retrieval arms use."""

    def rebuild(self, scope: str, rows: dict[str, tuple[str, str]], stamp: str) -> object: ...

    def search(self, query: str, scope: str, limit: int) -> list[dict[str, object]]: ...


def margin_repo(explicit: Path | str | None = None) -> Path:
    """The Margin checkout: the explicit path (`--margin-repo`) or `$MARGIN_REPO`. Fails with a message that says what to set."""
    value = str(explicit) if explicit else os.environ.get(REPO_ENV, "")
    if not value:
        raise MarginMissing(f"this needs a Margin checkout: set {REPO_ENV}=<path to a clone of botchway44/margin> (or pass --margin-repo). The benchmark reads it and never copies it.")
    repo = Path(value).expanduser().resolve()
    if not (repo.joinpath(*STORE_SRC) / "chatstore" / "fts_files.py").is_file():
        raise MarginMissing(f"{repo} is not a Margin checkout: {Path(*STORE_SRC, 'chatstore', 'fts_files.py')} is missing (set {REPO_ENV} to the folder that holds store/ and ui/).")
    return repo


def available() -> bool:
    """True when `$MARGIN_REPO` names a usable Margin checkout (used by the tests to skip with a reason)."""
    try:
        margin_repo()
    except MarginMissing:
        return False
    return True


def use_chatstore(explicit: Path | str | None = None) -> Path:
    """Put Margin's `store/src` on the import path, so `import chatstore` works. Returns the checkout. Idempotent."""
    repo = margin_repo(explicit)
    src = str(repo.joinpath(*STORE_SRC))
    if src not in sys.path:
        sys.path.insert(0, src)
    return repo


def file_index(path: Path) -> FileIndexLike:
    """Margin's shipped FTS5 file index (the notebook and episode search) at `path`."""
    use_chatstore()
    module = importlib.import_module("chatstore.fts_files")
    index: FileIndexLike = module.FileIndex(path)
    return index


def commit(repo: Path) -> str:
    """`git -C <repo> rev-parse HEAD`; 'unknown' when it is not a git checkout."""
    done = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return done.stdout.strip() or "unknown"


def cli_path(explicit: Path | str | None = None) -> Path:
    """The built margin-cli (`dist/bin.js`): the explicit path or `$MARGIN_CLI`."""
    value = str(explicit) if explicit else os.environ.get(CLI_ENV, "")
    if not value:
        raise MarginMissing(f"this needs the built margin-cli: set {CLI_ENV}=<margin checkout>/ui/apps/margin-cli/dist/bin.js (build it there with `npm run build:all`).")
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise MarginMissing(f"{CLI_ENV} points at {path}, which is not a file (build the CLI first).")
    return path


def cli_version(bin_path: Path) -> str:
    """The `version` in the margin-cli package.json above `dist/bin.js`; 'unknown' when there is none."""
    for folder in list(bin_path.resolve().parents)[:3]:
        manifest = folder / "package.json"
        if manifest.is_file():
            try:
                data: object = json.loads(manifest.read_text(encoding="utf-8"))
            except ValueError:
                return "unknown"
            version = data.get("version") if isinstance(data, dict) else None
            return version if isinstance(version, str) else "unknown"
    return "unknown"


def provenance(repo: Path | None = None, cli: Path | None = None) -> dict[str, str]:
    """What every results file records about Margin: its commit and the margin-cli version ('not used' / 'unknown' when absent)."""
    if repo is None:
        value = os.environ.get(REPO_ENV, "")
        repo = Path(value).expanduser() if value else None
    return {
        "margin_repo_commit": commit(repo) if repo is not None else "not used",
        "margin_cli_version": cli_version(cli) if cli is not None else "not used",
    }
