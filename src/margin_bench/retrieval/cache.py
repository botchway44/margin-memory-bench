"""An on-disk cache of vectors, so a text is embedded once, however many questions share it (LongMemEval's haystacks reuse many sessions). Stdlib only."""

from __future__ import annotations

import hashlib
import sqlite3
from array import array
from pathlib import Path


def key_of(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}\n{text}".encode()).hexdigest()


class VectorCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)  # one caller at a time is the callers' job (margin_bench.e2e's proxy threads share it under a lock)
        self._db.execute("CREATE TABLE IF NOT EXISTS vec (k TEXT PRIMARY KEY, v BLOB NOT NULL)")

    def get(self, keys: list[str]) -> dict[str, array[float]]:
        found: dict[str, array[float]] = {}
        for start in range(0, len(keys), 500):
            part = keys[start : start + 500]
            marks = ",".join("?" * len(part))
            for key, blob in self._db.execute(f"SELECT k, v FROM vec WHERE k IN ({marks})", part):
                vector: array[float] = array("f")
                vector.frombytes(blob)
                found[str(key)] = vector
        return found

    def put(self, items: dict[str, array[float]]) -> None:
        with self._db:
            self._db.executemany("INSERT OR REPLACE INTO vec(k, v) VALUES (?, ?)", [(k, v.tobytes()) for k, v in items.items()])

    def close(self) -> None:
        self._db.close()
