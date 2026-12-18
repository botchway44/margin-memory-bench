"""A hash of a store folder's contents, so two copies of one fed store can be shown byte-identical (the shared-feed test) and a result can say which store it asked."""

from __future__ import annotations

import hashlib
import sqlite3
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


SQLITE_MAGIC = b"SQLite format 3\x00"
SIDE_FILES = ("-wal", "-shm", "-journal")  # a checkpoint moves rows between these and the main file: they are not content


def _is_sqlite(path: Path) -> bool:
    with path.open("rb") as handle:
        return handle.read(len(SQLITE_MAGIC)) == SQLITE_MAGIC


def _sqlite_rows(path: Path) -> bytes:
    """Every table of the database as (name, columns, rows sorted): the same rows give the same bytes whatever the file layout, free pages or insertion order."""
    digest = hashlib.sha256()
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        for (name,) in db.execute("select name from sqlite_master where type = 'table' and name not like 'sqlite_%' order by name").fetchall():
            cursor = db.execute(f'select * from "{name}"')
            columns = [c[0] for c in cursor.description]
            digest.update(f"{name}\0{columns}\0".encode())
            for row in sorted(repr(r) for r in cursor.fetchall()):
                digest.update(row.encode() + b"\0")
    finally:
        db.close()
    return digest.digest()


def content_sha256(folder: Path) -> str:
    """Like `dir_sha256`, but a SQLite file is hashed by its rows (and its `-wal`, `-shm` and `-journal` files are left out), so two copies of one store hash alike after a checkpoint."""
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and p.name not in IGNORED and not p.name.endswith(SIDE_FILES)):
        digest.update(f"{path.relative_to(folder)}\0".encode())
        if _is_sqlite(path):
            digest.update(_sqlite_rows(path))
        else:
            digest.update(f"{path.stat().st_size}\0".encode())
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(8 << 20), b""):
                    digest.update(block)
    return digest.hexdigest()
