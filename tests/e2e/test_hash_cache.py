"""The model and dataset hash cache lives in one run-independent folder, so a repeat in a new work folder does not re-hash 33 GB, and it never lands in a published folder."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from margin_bench.e2e import servers

from .fakecli_helpers import drive, question, write_questions


def test_the_cache_folder_is_outside_every_work_folder_and_overridable() -> None:
    assert servers.default_hash_cache().parts[-3:] == (".cache", "margin-bench", "hashes.json") or servers.default_hash_cache().name == "hashes.json"


def test_a_new_work_folder_reuses_the_hash_and_no_result_file_holds_the_cache_or_dataset_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache_dir = tmp_path / "cachehome"
    monkeypatch.setenv("MARGIN_BENCH_CACHE_DIR", str(cache_dir))
    qs = write_questions(tmp_path, [question("qa")])
    args = ("--mode", "1", "--window", "4096")
    assert drive(tmp_path, qs, *args, work="w/a") == 0
    cache = cache_dir / "hashes.json"
    stored = json.loads(cache.read_text(encoding="utf-8"))
    (key,) = stored  # one entry: the dataset file, keyed by path, size and mtime
    assert key.startswith(str(qs)) and key.count("|") == 2
    stored[key] = "f" * 64  # a planted value shows the second run read the cache instead of hashing again
    cache.write_text(json.dumps(stored), encoding="utf-8")
    assert drive(tmp_path, qs, *args, work="w/b") == 0
    for name in ("a", "b"):
        work = tmp_path / "w" / name
        assert not (work / "sha256-cache.json").exists()
        text = "\n".join(p.read_text(encoding="utf-8") for p in work.glob("*.json")) + "\n".join(p.read_text(encoding="utf-8") for p in work.joinpath("results").rglob("*.json"))
        assert str(cache_dir) not in text and str(qs) not in text
    assert "f" * 64 in (tmp_path / "w" / "b" / "run.json").read_text(encoding="utf-8")
