"""Feed then ask (owner, 2026-12-18): gemma alone feeds every store, then Qwen4 asks against snapshot copies. Offline, with the fake margin-cli and the fake model servers.

The spy records every server start (which model, how many GPU layers for the summary) and every stop, so the tests can say what was loaded together.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Self

import pytest

from margin_bench.e2e import askphase, servers
from margin_bench.e2e.hybrid import Embedding
from margin_bench.e2e.procs import Managed, ProcessManager

from .fake_store import FakeDense
from .fakecli_helpers import commands, drive, question, result, write_questions

Event = tuple[str, str, int]  # ("start" | "stop", "summary" | "chat", ngl (summary) or window (chat))


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[Event]]:
    events: list[Event] = []
    names: dict[int, str] = {}
    start_summary, start_chat, stop = servers.start_summary_server, servers.start_chat_server, ProcessManager.stop

    def summary(procs: ProcessManager, spec: servers.ServerSpec, ngl: int, log_dir: Path) -> servers.Server:
        server = start_summary(procs, spec, ngl, log_dir)
        names[server.pid] = "summary"
        events.append(("start", "summary", ngl))
        return server

    def chat(procs: ProcessManager, spec: servers.ServerSpec, window: int, log_dir: Path) -> servers.Server:
        server = start_chat(procs, spec, window, log_dir)
        names[server.pid] = "chat"
        events.append(("start", "chat", window))
        return server

    def stopped(self: ProcessManager, child: Managed, grace: float = 8.0) -> None:
        if child.pid in names:
            events.append(("stop", names.pop(child.pid), 0))
        stop(self, child, grace)

    monkeypatch.setattr(servers, "start_summary_server", summary)
    monkeypatch.setattr(servers, "start_chat_server", chat)
    monkeypatch.setattr(ProcessManager, "stop", stopped)
    yield events


def fed_markers(work: Path) -> list[Path]:
    return sorted((work / "stores").glob("*.fed.json"))


def test_the_feed_phase_starts_only_the_summary_model_and_writes_no_answer(tmp_path: Path, spy: list[Event]) -> None:
    qs = write_questions(tmp_path, [question("qa"), question("qb")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--phase", "feed") == 0
    assert spy == [("start", "summary", 99), ("stop", "summary", 0)]  # gemma on the GPU alone; Qwen4 never started
    assert len(fed_markers(tmp_path / "work")) == 2 and commands(tmp_path, "ingest") == 2 and commands(tmp_path, "ask") == 0
    assert not (tmp_path / "work" / "results").exists()


def test_the_ask_phase_runs_qwen_with_the_summary_model_on_the_cpu_and_asks_from_snapshots(tmp_path: Path, spy: list[Event]) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--phase", "feed") == 0
    spy.clear()
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--phase", "ask") == 0
    assert ("start", "summary", 99) not in spy and ("start", "summary", 0) in spy and ("start", "chat", 4096) in spy
    assert commands(tmp_path, "ingest") == 1 and commands(tmp_path, "snapshot") == 1 and commands(tmp_path, "ask") == 1  # no refeed; the ask ran on a snapshot copy
    got = result(tmp_path / "work", "qa")
    assert str(got["answer"]).startswith("found:") and got["snapshot_sha256"] and got["fed_store_sha256"]


def test_both_never_has_qwen_and_gemma_on_the_gpu_together(tmp_path: Path, spy: list[Event]) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096") == 0  # --phase both is the default
    live: set[tuple[str, int]] = set()
    for action, kind, value in spy:
        if action == "start":
            if kind == "chat":
                assert not [x for x in live if x[0] == "summary" and x[1] > 0], f"chat started while gemma holds the GPU: {spy}"
            live.add((kind, value))
        else:
            live = {x for x in live if x[0] != kind}
    assert [e[:2] for e in spy][:2] == [("start", "summary"), ("stop", "summary")] and ("start", "chat", 4096) in spy and live == set()


def test_a_crash_between_the_phases_resumes_at_the_ask_phase_without_refeeding(tmp_path: Path) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--phase", "feed") == 0  # the run died after feeding
    assert commands(tmp_path, "ingest") == 1
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096") == 0  # a fresh start, both phases
    assert commands(tmp_path, "ingest") == 1 and commands(tmp_path, "ask") == 1 and result(tmp_path / "work", "qa")["answer"]


class StubHybrid:
    """Stands in for the proxy: passes the store URL through."""

    def __init__(self, store_url: str, _dense: object) -> None:
        self.url = store_url

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def index_store(self) -> None:
        return None

    def report(self) -> dict[str, object]:
        return {"stub": True}


def test_fts5_and_hybrid_ask_from_the_same_fed_store_the_feed_runs_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(askphase, "Hybrid", StubHybrid)
    from margin_bench.e2e import run as runmod

    monkeypatch.setattr(runmod, "start_embedding", lambda _procs, _work: Embedding(dense=FakeDense({}, {}), model="fake", sha256="x", pid=None))
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--arm", "margin", "--arm", "hybrid") == 0
    assert commands(tmp_path, "ingest") == 1 and commands(tmp_path, "snapshot") == 2 and commands(tmp_path, "ask") == 2
    a, b = result(tmp_path / "work", "qa", arm="margin"), result(tmp_path / "work", "qa", arm="hybrid")
    assert a["snapshot_sha256"] and a["snapshot_sha256"] == b["snapshot_sha256"] and a["fed_store_sha256"] == b["fed_store_sha256"]
    assert a["feed_names"] == b["feed_names"]  # one chat id for both arms: the summary wording cannot differ between them


def test_the_floor_and_oracle_arms_keep_their_own_feeds(tmp_path: Path) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "65536", "--arm", "margin", "--arm", "floor", "--arm", "oracle") == 0
    assert commands(tmp_path, "ingest") == 3
    shas = {a: result(tmp_path / "work", "qa", window=65536, arm=a)["fed_store_sha256"] for a in ("margin", "floor", "oracle")}
    assert len(set(shas.values())) == 3


def test_a_failed_feed_is_retried_once_then_drops_the_question_from_every_arm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    flag = tmp_path / "fail-ingest"
    flag.write_text("2", encoding="utf-8")  # the first feed that runs (qa, margin) fails twice: the attempt and its one retry; every later ingest works
    monkeypatch.setenv("FAKE_CLI_FAIL_INGEST", str(flag))
    qs = write_questions(tmp_path, [question("qa"), question("qb")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--arm", "margin", "--arm", "floor") == 0
    work = tmp_path / "work"
    assert sorted(p.name for p in (work / "results").rglob("*.json")) == ["qb.r1.json", "qb.r1.json"]  # qb answered in both arms; qa in neither
    assert [p.parent.name for p in (work / "failed").rglob("qa.r1.json")] == ["margin"]  # the failed feed is recorded once ...
    assert commands(tmp_path, "ingest") == 2 + 1 and commands(tmp_path, "seed") == 1  # qa margin twice, qb margin; qb floor fits nothing at 4096 and is seeded empty; qa's floor feed never started


def test_a_feed_that_fails_once_is_retried_and_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    flag = tmp_path / "fail-ingest"
    flag.write_text("1", encoding="utf-8")
    monkeypatch.setenv("FAKE_CLI_FAIL_INGEST", str(flag))
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096") == 0
    assert str(result(tmp_path / "work", "qa")["answer"]).startswith("found:") and commands(tmp_path, "ingest") == 2
    retries = result(tmp_path / "work", "qa")["retries"]
    assert isinstance(retries, list) and len(retries) == 1 and "feed" in str(retries[0]).lower()


def test_reverse_order_runs_the_questions_last_to_first_and_is_recorded(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from margin_bench.e2e import compare_repeats

    qs = write_questions(tmp_path, [question("qa"), question("qb"), question("qc")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--order", "forward", work="a") == 0
    forward = [line.split()[0] for line in capsys.readouterr().out.splitlines() if " margin: exit" in line]
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--order", "reverse", work="b") == 0
    backward = [line.split()[0] for line in capsys.readouterr().out.splitlines() if " margin: exit" in line]
    assert forward == ["qa", "qb", "qc"] and backward == ["qc", "qb", "qa"]
    assert json.loads((tmp_path / "a" / "run.json").read_text(encoding="utf-8"))["config"]["order"] == "forward"
    assert json.loads((tmp_path / "b" / "run.json").read_text(encoding="utf-8"))["config"]["order"] == "reverse"
    compared = compare_repeats.compare(tmp_path / "a", tmp_path / "b")
    assert (compared.order_a, compared.order_b) == ("forward", "reverse") and "(different orders)" in compare_repeats.render(compared)
