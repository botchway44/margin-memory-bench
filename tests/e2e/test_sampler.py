"""The memory sampler writes the chat server's resident size and the swap into run.json at the start of each window and keeps the peak (offline: readers injected)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from margin_bench.e2e import memcheck, sampler

from .fakecli_helpers import drive, question, write_questions


def test_run_json_gets_memory_per_window_with_the_peak(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    readings = iter([1_000, 3_000, 2_000])  # start of the window, after question 1, after question 2
    monkeypatch.setattr(sampler, "read_rss", lambda _pid: next(readings))
    monkeypatch.setattr(sampler, "read_swap", lambda: 777)
    qs = write_questions(tmp_path, [question("qa"), question("qb")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096") == 0
    memory = json.loads((tmp_path / "work" / "run.json").read_text(encoding="utf-8"))["memory"]["4096"]
    assert memory["start"]["chat_rss_bytes"] == 1_000 and memory["start"]["swap_used_bytes"] == 777 and memory["start"]["timestamp"]
    assert memory["peak_chat_rss_bytes"] == 3_000 and memory["latest"]["chat_rss_bytes"] == 2_000


def test_the_config_hash_survives_the_notes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sampler, "read_rss", lambda _pid: 5)
    monkeypatch.setattr(sampler, "read_swap", lambda: 0)
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096") == 0
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096") == 0  # a second invocation passes the configuration guard


def test_unreadable_swap_and_rss_are_recorded_as_unavailable_not_a_crash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_a: object, **_k: object) -> int:
        raise memcheck.MemoryRefused("vm_stat is not available")

    monkeypatch.setattr(memcheck, "read_memory", refuse)
    
    def no_ps(*_a: object, **_k: object) -> object:
        raise FileNotFoundError("ps")

    monkeypatch.setattr(sampler, "subprocess", SimpleNamespace(run=no_ps))  # only the sampler's `ps` goes missing, not every subprocess in the test run
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096") == 0
    memory = json.loads((tmp_path / "work" / "run.json").read_text(encoding="utf-8"))["memory"]["4096"]
    assert memory["start"]["swap_used_bytes"] == "unavailable" and memory["start"]["chat_rss_bytes"] == 0
