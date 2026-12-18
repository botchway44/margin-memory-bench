"""A hash of a store folder's contents, so two copies of one fed store can be shown byte-identical (the shared-feed test) and a result can say which store it asked."""

from __future__ import annotations

import hashlib
from pathlib import Path

IGNORED = frozenset({"stack.pid"})  # the running store's own pid file is not store content


def dir_sha256(folder: Path) -> str:
    """sha256 over every file under `folder` in sorted order: its relative path, its size and its bytes."""
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and p.name not in IGNORED):
        digest.update(f"{path.relative_to(folder)}\0{path.stat().st_size}\0".encode())
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 << 20), b""):
                digest.update(block)
    return digest.hexdigest()
