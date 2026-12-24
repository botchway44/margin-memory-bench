"""The hybrid-product arm (C-445, slice S6 d): the product's own hybrid search, no proxy. The store starts with MARGIN_SEARCH=hybrid and `--embedding-url <the bench's CPU embedding
server>`; the ask waits for the store's index to drain. Offline, with the fake margin-cli (it records the environment and the arguments of every `stack`) and a stubbed wait.

The real store needs slice S4 (`--embedding-url`) and a margin-cli `stack --embedding-url` pass-through: nothing here proves them.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from margin_bench.e2e import arms, askphase, product
from margin_bench.e2e import run as runmod
from margin_bench.e2e.feedphase import group_of
from margin_bench.e2e.hybrid import Embedding
from margin_bench.e2e.product import IndexStatus, IndexTimeout

from .fake_store import FakeDense
from .fakecli_helpers import cli_log, commands, drive, question, result, write_questions

ARM = "hybrid-product"
URL = "http://127.0.0.1:59999"
DONE = {"mode": "on", "model": "ready", "queued_messages": 0, "queued_pages": 0, "embedded_messages": 12, "embedded_pages": 3, "waiting": None}


def embedding() -> Embedding:
    return Embedding(dense=FakeDense({}, {}), model="bge-small", sha256="e" * 64, pid=None, url=URL, file="bge-small-en-v1.5-q8_0.gguf", server_version="version: 1 (abc)")


@pytest.fixture
def wired(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The embedding server is a stub and the wait is a spy that writes its call into the fake CLI's log (so its place among the commands is visible)."""
    waited: list[str] = []

    def wait(store_url: str, **_kwargs: object) -> IndexStatus:
        waited.append(store_url)
        with (tmp_path / "cli.log").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"command": "wait", "store": store_url}) + "\n")
        return product.parse_status(DONE)

    class NoProxy:
        def __init__(self, *_a: object, **_k: object) -> None:
            raise AssertionError("the product arm must not start the proxy")

    monkeypatch.setattr(askphase, "wait_indexed", wait)
    monkeypatch.setattr(askphase, "Hybrid", NoProxy)
    monkeypatch.setattr(runmod, "start_embedding", lambda _procs, _work: embedding())
    return waited


def test_the_arm_is_a_memory_arm_in_both_modes_that_shares_the_memory_feed() -> None:
    assert ARM in arms.ARMS and ARM in arms.MEMORY_ARMS and arms.uses_modes(ARM) == (1, 2) and group_of(ARM) == "memory" and arms.ask_flags(ARM) == []


def test_the_search_environment_is_hybrid_for_the_product_arm_and_fts_for_every_other_arm() -> None:
    assert product.search_env(ARM) == {"MARGIN_SEARCH": "hybrid"}
    for other in ("margin", "hybrid", "floor", "oracle"):
        assert product.search_env(other) == {"MARGIN_SEARCH": "fts"}  # also when the owner's shell has MARGIN_SEARCH=hybrid


def test_the_store_arguments_of_the_arm_name_the_embedding_server_and_the_others_do_not(tmp_path: Path) -> None:
    assert product.store_extra(ARM, tmp_path / "copy", URL) == ["--data-dir", str(tmp_path / "copy"), "--embedding-url", URL]
    assert product.store_extra("margin", tmp_path / "copy", URL) == ["--data-dir", str(tmp_path / "copy")]


def test_dry_run_lists_the_arm_in_both_modes_and_still_refuses_an_unknown_arm(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    base = ["--cli", "x", "--work", str(tmp_path / "w"), "--questions", str(qs), "--window", "4096", "--dry-run"]
    assert runmod.main([*base, "--mode", "1", "--mode", "2", "--arm", ARM]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "2 runs, 0 finished, 2 to do" and [ln for ln in lines if ln.startswith("would run")] == [
        f"would run qa mode 1 window 4096 arm {ARM} background-jobs off", f"would run qa mode 2 window 4096 arm {ARM} background-jobs off"]
    with pytest.raises(SystemExit):
        runmod.main([*base, "--mode", "1", "--arm", "hybrid-products"])


def test_the_arm_starts_a_hybrid_store_with_the_embedding_url_waits_then_asks_and_starts_no_proxy(tmp_path: Path, wired: list[str]) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--arm", ARM) == 0
    stacks = [e for e in cli_log(tmp_path) if e["command"] == "stack"]
    feed, ask = stacks[0], stacks[1]
    assert feed["search"] == "fts" and feed["embedding_url"] == ""  # the feed stack: words only, no embedding server needed while the summary model runs
    assert ask["search"] == "hybrid" and ask["embedding_url"] == URL
    names = [e["command"] for e in cli_log(tmp_path)]
    assert names.index("wait") < names.index("ask") and names.count("wait") == 1 and len(wired) == 1
    assert commands(tmp_path, "ask") == 1 and wired[0].startswith("http://127.0.0.1:")  # one ask, at the store itself (the NoProxy stub fails the run if a proxy is built)


def test_the_margin_arm_runs_words_only_and_never_sees_the_embedding_url(tmp_path: Path, wired: list[str]) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--arm", "margin") == 0
    ask = [e for e in cli_log(tmp_path) if e["command"] == "stack"][-1]
    assert ask["search"] == "fts" and ask["embedding_url"] == "" and wired == []


def test_it_shares_one_fed_store_with_the_fts5_arm_so_the_summary_wording_cannot_differ(tmp_path: Path, wired: list[str]) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--arm", "margin", "--arm", ARM) == 0
    assert commands(tmp_path, "ingest") == 1 and commands(tmp_path, "snapshot") == 2
    a, b = result(tmp_path / "work", "qa", arm="margin"), result(tmp_path / "work", "qa", arm=ARM)
    assert a["fed_store_sha256"] == b["fed_store_sha256"] and a["snapshot_sha256"] == b["snapshot_sha256"] and a["feed_names"] == b["feed_names"]


def test_every_result_records_the_arm_the_search_mode_the_model_the_server_and_the_final_counts(tmp_path: Path, wired: list[str]) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--arm", ARM) == 0
    got = result(tmp_path / "work", "qa", arm=ARM)
    versions = got["versions"]
    assert isinstance(versions, dict) and got["arm"] == ARM
    retrieval = versions["retrieval"]
    assert isinstance(retrieval, dict) and isinstance(retrieval.pop("index_wait_seconds"), float)  # how long the index wait took, to check the 600 s limit over a long run
    assert retrieval == {"active": ARM, "arm": ARM, "MARGIN_SEARCH": "hybrid", "proxy": False, "embedding_model": "bge-small", "embedding_file": "bge-small-en-v1.5-q8_0.gguf",
                         "embedding_sha256": "e" * 64, "embedding_server_version": "version: 1 (abc)", "index_status": DONE}


def test_run_json_records_the_same_provenance_and_the_final_counts_per_store(tmp_path: Path, wired: list[str]) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--arm", ARM) == 0
    run_json = json.loads((tmp_path / "work" / "run.json").read_text(encoding="utf-8"))
    section = run_json["hybrid_product"]
    assert section["arm"] == ARM and section["MARGIN_SEARCH"] == "hybrid" and section["embedding_file"] == "bge-small-en-v1.5-q8_0.gguf"
    assert section["embedding_sha256"] == "e" * 64 and section["embedding_server_version"] == "version: 1 (abc)"
    finals = section["final_status"]
    assert isinstance(finals, dict) and list(finals.values()) == [DONE]


def test_a_wait_that_times_out_drops_the_question_and_never_asks_with_a_half_built_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wired: list[str]) -> None:
    def stuck(_url: str, **_kwargs: object) -> IndexStatus:
        raise IndexTimeout("hybrid index not ready after 1s: queued_messages=7, queued_pages=2")

    monkeypatch.setattr(askphase, "wait_indexed", stuck)
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--arm", ARM) == 0
    assert commands(tmp_path, "ask") == 0
    failed = list((tmp_path / "work" / "failed").rglob("qa.r1.json"))
    assert len(failed) == 1 and "queued_messages=7" in failed[0].read_text(encoding="utf-8")


def test_the_run_starts_the_embedding_server_for_the_product_arm_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wired: list[str]) -> None:
    started: list[int] = []
    monkeypatch.setattr(runmod, "start_embedding", lambda _procs, _work: (started.append(1), embedding())[1])
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--arm", ARM) == 0
    assert started == [1]


def test_without_an_embedding_server_the_arm_fails_clearly_not_silently_as_words_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wired: list[str]) -> None:
    monkeypatch.setattr(runmod, "start_embedding", lambda _procs, _work: None)
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--arm", ARM) == 0
    assert commands(tmp_path, "ask") == 0 and "embedding" in "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "work" / "failed").rglob("qa.r1.json"))
