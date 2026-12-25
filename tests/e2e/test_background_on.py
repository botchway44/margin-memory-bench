"""The features-on feed (--background-jobs on): the idle chat-model stand-in, the drain before the store stops, the settings hash, and the ask phase that stays off. Offline, fake margin-cli."""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from margin_bench.e2e import idle_chat
from margin_bench.e2e.drain import RequestTimeout, drain
from margin_bench.e2e.procs import ProcessManager, pick_port, wait_http
from margin_bench.e2e.results import ConfigMismatch, Key, ResultStore

from .fakecli_helpers import cli_log, drive, question, write_questions


def fed(work: Path) -> dict[str, object]:
    (path,) = sorted((work / "stores").glob("*.fed.json"))
    return json.loads(path.read_text(encoding="utf-8"))


def stack_argvs(tmp_path: Path) -> list[list[str]]:
    found = [entry["argv"] for entry in cli_log(tmp_path) if entry["command"] == "stack"]
    return [[str(word) for word in argv] for argv in found if isinstance(argv, list)]


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_drain_loops_until_pages_and_tree_are_done() -> None:
    clock = Clock()
    pending, working = [5, 2, 0], [True, True, False]
    seen: list[str] = []

    def call(url: str, body: dict[str, object] | None) -> dict[str, object]:
        seen.append(url.rsplit("/api/", 1)[1].split("?")[0])
        if url.endswith("/summarize"):
            return {"pending": pending.pop(0), "failed": False}
        if url.endswith("/backfill"):
            return {"started": bool(working) and working[0]}
        return {"working": working.pop(0) if working else False}

    done = drain("http://x", ["c1", "c1"], 100, poll=1, sleep=clock.sleep, clock=clock, call=call)
    assert done.ok and done.left == [] and done.summarize_calls == 3 and seen.count("notebook/summarize") == 3 and seen[-1] == "memory/tree"


def test_drain_timeout_says_what_is_left() -> None:
    clock = Clock()
    done = drain("http://x", ["c1"], 10, poll=3, sleep=clock.sleep, clock=clock, call=lambda url, body: {"pending": 4, "failed": False})
    assert not done.ok and done.left == ["c1: pages"]


def test_drain_a_skipped_summarize_is_not_done() -> None:
    """pending None (the store skipped: chat model busy or unreachable) must not pass as drained."""
    clock = Clock()
    done = drain("http://x", ["c1"], 5, poll=1, sleep=clock.sleep, clock=clock, call=lambda url, body: {"summarized": 0, "pending": None, "failed": False})
    assert not done.ok


def test_idle_chat_stub_answers_slots_idle_and_refuses_and_logs_writes(tmp_path: Path) -> None:
    log = tmp_path / "idle.jsonl"
    port = pick_port()
    with ProcessManager(tmp_path / "logs") as procs:
        child = procs.start("idle", [sys.executable, "-m", "margin_bench.e2e.idle_chat", "--port", str(port), "--log", str(log)])
        wait_http(f"http://127.0.0.1:{port}/health", 30, child.alive)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/slots", timeout=5) as reply:
            assert json.loads(reply.read()) == [{"id": 0, "is_processing": False}]
        assert idle_chat.requests(log) == 0
        post = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=b'{"messages": []}', method="POST")
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(post, timeout=5)
        assert refused.value.code == 503
        assert idle_chat.requests(log) == 1 and json.loads(log.read_text(encoding="utf-8"))["path"] == "/v1/chat/completions"


def test_features_on_feed_passes_the_flag_and_the_idle_stub_drains_and_proves_no_chat_request(tmp_path: Path) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--phase", "feed", "--background-jobs", "on") == 0
    (argv,) = stack_argvs(tmp_path)
    assert argv[argv.index("--background-jobs") + 1] == "on" and argv[argv.index("--model") + 1].startswith("http://127.0.0.1:")
    marker = fed(tmp_path / "work")
    assert marker["drain"] == "ok" and marker["chat_model_requests"] == 0 and marker["background_jobs"] is True and marker["drain_left"] == []
    assert marker["drain_summarize_calls"] == 2  # 5 pending pages, 3 a call (fake_cli)


def test_without_the_stub_the_fake_store_skips_so_the_stub_is_what_makes_the_jobs_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLI_NEVER_DRAIN", "1")
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--phase", "feed", "--background-jobs", "on", "--drain-timeout", "1") == 0
    marker = fed(tmp_path / "work")
    assert marker["drain"] == "drain_timeout" and marker["drain_left"]
    notes = json.loads((tmp_path / "work" / "run.json").read_text(encoding="utf-8"))["notes"]
    assert list(notes["drain_timeout"].values()) == [marker["drain_left"]]


def test_the_ask_phase_stays_off_and_has_no_chat_model_url_in_the_stack_command(tmp_path: Path) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--background-jobs", "on") == 0
    feed_stack, ask_stack = stack_argvs(tmp_path)
    assert feed_stack[feed_stack.index("--background-jobs") + 1] == "on"
    assert ask_stack[ask_stack.index("--background-jobs") + 1] == "off"
    got = ResultStore(tmp_path / "work").read(Key("qa", 1, 4096, "margin", True))
    assert got["background_jobs"] is False and got["feed_background_jobs"] is True  # the ask ran with the jobs off
    versions = got["versions"]
    assert isinstance(versions, dict) and versions["background_jobs"] is False and versions["feed_background_jobs"] is True


def test_a_work_folder_cannot_be_resumed_with_the_other_setting(tmp_path: Path) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--phase", "feed") == 0
    with pytest.raises(ConfigMismatch, match="feed_background_jobs"):
        drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--phase", "feed", "--background-jobs", "on")


def test_off_runs_keep_their_settings_hash_and_start_no_stub(tmp_path: Path) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--phase", "feed") == 0
    config = json.loads((tmp_path / "work" / "run.json").read_text(encoding="utf-8"))["config"]
    assert "feed_background_jobs" not in config
    (argv,) = stack_argvs(tmp_path)
    assert argv[argv.index("--background-jobs") + 1] == "off" and "--model" not in argv
    assert "drain" not in fed(tmp_path / "work")


def test_a_request_to_the_idle_chat_stub_fails_the_feed_loudly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("FAKE_CLI_ASK_CHAT", "1")
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--background-jobs", "on") == 0
    work = tmp_path / "work"
    assert list((work / "stores").glob("*.fed.json")) == []  # the feed is FAILED, so nothing is asked on it
    assert "CHAT MODEL WAS ASKED TO WRITE" in capsys.readouterr().out
    notes = json.loads((work / "run.json").read_text(encoding="utf-8"))["notes"]
    assert next(iter(notes["chat_model_requests"].values())) >= 1
    failed = ResultStore(work).failed_path(Key("qa", 1, 4096, "margin", True))
    assert failed.is_file() and "chat model" in failed.read_text(encoding="utf-8")


def test_an_off_run_resumed_with_on_is_refused_and_so_is_on_resumed_with_off(tmp_path: Path) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--phase", "feed", "--background-jobs", "on") == 0
    with pytest.raises(ConfigMismatch, match="feed_background_jobs"):
        drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--phase", "feed")


def test_a_request_timeout_counts_as_still_pending_not_a_failure() -> None:
    clock = Clock()
    answers: list[object] = [RequestTimeout("slow"), {"pending": 0, "failed": False}, {"started": False}, {"working": False}]

    def call(url: str, body: dict[str, object] | None) -> dict[str, object]:
        item = answers.pop(0)
        if isinstance(item, RequestTimeout):
            raise item
        assert isinstance(item, dict)
        return item

    done = drain("http://x", ["c1"], 100, poll=1, sleep=clock.sleep, clock=clock, call=call)
    assert done.ok and done.summarize_calls == 2


def test_a_page_that_keeps_failing_is_recorded_as_stuck_and_the_next_chat_goes_on() -> None:
    clock = Clock()
    seen: list[str] = []

    def call(url: str, body: dict[str, object] | None) -> dict[str, object]:
        chat = str((body or {}).get("conv", ""))
        if url.endswith("/summarize"):
            seen.append(chat)
            return {"pending": 4, "failed": True} if chat == "c1" else {"pending": 0, "failed": False}
        return {"started": False} if url.endswith("/backfill") else {"working": False}

    done = drain("http://x", ["c1", "c2"], 100000, poll=1, sleep=clock.sleep, clock=clock, call=call)
    assert not done.ok and len(done.stuck) == 1 and done.stuck[0].startswith("c1: pages failed (pending 4") and clock.now < 100
    assert seen.count("c1") <= 10 and "c2" in seen
