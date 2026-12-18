"""The copies of one fed store are compared: a content-level hash (rows of every SQLite table, in a canonical order) and a report warning when arms of one feed disagree."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from margin_bench.e2e import fakeset, report
from margin_bench.e2e.storehash import content_sha256, dir_sha256


def make_db(path: Path, rows: list[tuple[int, str]], vacuum: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as db:
        db.execute("create table chats (id integer, name text)")
        db.executemany("insert into chats values (?, ?)", rows)
    if vacuum:
        connection = sqlite3.connect(path)
        connection.execute("vacuum")
        connection.close()


def test_the_content_hash_ignores_row_order_and_file_layout_but_not_content(tmp_path: Path) -> None:
    make_db(tmp_path / "a" / "s.db", [(1, "x"), (2, "y")])
    make_db(tmp_path / "b" / "s.db", [(2, "y"), (1, "x")], vacuum=True)
    make_db(tmp_path / "c" / "s.db", [(1, "x"), (2, "CHANGED")])
    assert dir_sha256(tmp_path / "a") != dir_sha256(tmp_path / "b")  # the bytes differ ...
    assert content_sha256(tmp_path / "a") == content_sha256(tmp_path / "b")  # ... the rows do not
    assert content_sha256(tmp_path / "a") != content_sha256(tmp_path / "c")


def test_plain_files_and_wal_side_files(tmp_path: Path) -> None:
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "notes.txt").write_text("same", encoding="utf-8")
    (tmp_path / "b" / "s.db-wal").write_bytes(b"checkpoint noise")
    assert content_sha256(tmp_path / "a") == content_sha256(tmp_path / "b")
    (tmp_path / "b" / "notes.txt").write_text("other", encoding="utf-8")
    assert content_sha256(tmp_path / "a") != content_sha256(tmp_path / "b")


def patch(work: Path, arm: str, snapshot: str) -> None:
    path = work / "results" / "bg-off" / "mode1" / "65536" / arm / "q01.r1.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**document, "fed_store_sha256": "FED", "snapshot_sha256": snapshot}), encoding="utf-8")


def failures(tmp_path: Path, margin: str, hybrid: str) -> str:
    work = tmp_path / "work"
    fakeset.build(work)
    patch(work, "margin", margin)
    patch(work, "hybrid", hybrid)
    assert report.main(["--work", str(work), "--out", str(tmp_path / "out")]) == 0
    return (tmp_path / "out" / "failures.md").read_text(encoding="utf-8")


def test_arms_of_one_feed_with_different_snapshot_hashes_are_flagged(tmp_path: Path) -> None:
    text = failures(tmp_path, "AAAA", "BBBB")
    assert "WARNING" in text and "q01" in text and "snapshot" in text


def test_matching_snapshot_hashes_raise_no_flag(tmp_path: Path) -> None:
    assert "snapshot" not in failures(tmp_path, "AAAA", "AAAA")
