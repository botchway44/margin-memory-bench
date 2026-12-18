"""The runner's bookkeeping, with no margin-cli and no model: result files and resume, the configuration guard, the real server command lines, and the
answer to the plan's question 2d (are page summaries searchable?)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from margin_bench import margin
from margin_bench.e2e import run, servers
from margin_bench.e2e.procs import LIVE_PORTS, refuse_live_argv
from margin_bench.e2e.results import ConfigMismatch, Key, Result, ResultStore, config_hash
from margin_bench.e2e.testing import TINY


def fake_result(key: Key, answer: str = "x") -> Result:
    return Result(
        schema=1, run_id="r", config_hash="h", run_start="t", qid=key.qid, qtype="t", abstention=False, mode=key.mode, window=key.window, arm=key.arm,
        repeat=key.repeat, background_jobs=key.background_jobs, answer=answer, exit="complete", cli_exit_code=0, tool_calls=[], compactions=[],
        compaction_failed=0, feed_events=0, padded_turns=[], prompt_n=0, predicted_n=0, request_hashes=[], ms={}, versions={},
    )


def dry(work: Path, capsys: pytest.CaptureFixture[str], *extra: str) -> str:
    cli = work.parent / "bin.js"
    cli.write_text("", encoding="utf-8")
    code = run.main(["--cli", str(cli), "--work", str(work), "--questions", str(TINY), "--mode", "1", "--window", "4096", "--dry-run", "--allow-revealing-path", *extra])
    assert code == 0
    return capsys.readouterr().out


def test_a_finished_question_is_skipped_by_the_plan(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    work = tmp_path / "work"
    assert dry(work, capsys, "--ids", "q1,q2").splitlines()[0] == "2 runs, 0 finished, 2 to do"
    ResultStore(work).write(Key("q1", 1, 4096, "margin", False), fake_result(Key("q1", 1, 4096, "margin", False)))
    out = dry(work, capsys, "--ids", "q1,q2").splitlines()
    assert out[0] == "2 runs, 1 finished, 1 to do" and out[1] == "would run q2 mode 1 window 4096 arm margin background-jobs off"


def test_background_jobs_on_and_off_are_separate_results(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    work = tmp_path / "work"
    off = Key("q1", 1, 4096, "margin", False)
    ResultStore(work).write(off, fake_result(off))
    assert "1 finished" in dry(work, capsys, "--ids", "q1")
    assert "0 finished" in dry(work, capsys, "--ids", "q1", "--background-jobs", "on")
    assert "bg-off" in str(off.relative()) and "bg-on" in str(Key("q1", 1, 4096, "margin", True).relative())


def test_a_result_is_written_whole_or_not_at_all(tmp_path: Path) -> None:
    store = ResultStore(tmp_path)
    key = Key("q1", 2, 16384, "margin", True)
    path = store.write(key, fake_result(key, "Lisbon"))
    assert path == tmp_path / "results" / "bg-on" / "mode2" / "16384" / "margin" / "q1.r1.json"
    assert json.loads(path.read_text(encoding="utf-8"))["answer"] == "Lisbon" and not list(path.parent.glob(".*.tmp"))
    assert store.read(key)["background_jobs"] is True


def test_a_resume_under_another_configuration_is_refused(tmp_path: Path) -> None:
    store = ResultStore(tmp_path)
    first = store.check_config({"cli_commit": "abc", "models": {"kind": "fake"}})
    assert store.check_config({"cli_commit": "abc", "models": {"kind": "fake"}}) == first
    with pytest.raises(ConfigMismatch):
        store.check_config({"cli_commit": "def", "models": {"kind": "fake"}})
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})


def test_a_work_folder_inside_a_git_checkout_is_refused() -> None:
    inside = Path(__file__).resolve().parent / "scratch-work"
    assert run.inside_repo(inside) and not run.inside_repo(Path("/tmp") / "lme-outside")
    with pytest.raises(SystemExit):
        run.main(["--cli", "x", "--work", str(inside), "--questions", str(TINY), "--mode", "1", "--window", "4096", "--dry-run"])


def test_an_arm_that_is_not_built_yet_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        run.main(["--cli", "x", "--work", str(tmp_path / "w"), "--questions", str(TINY), "--mode", "1", "--window", "4096", "--arm", "no-such-arm", "--dry-run"])


def test_the_hybrid_arm_is_planned_in_both_modes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lines = plan(tmp_path, capsys, "--mode", "1", "--mode", "2", "--arm", "hybrid", "--ids", "q1")
    assert [line for line in lines if line.startswith("would run")] == [
        "would run q1 mode 1 window 4096 arm hybrid background-jobs off", "would run q1 mode 2 window 4096 arm hybrid background-jobs off"]


def plan(tmp_path: Path, capsys: pytest.CaptureFixture[str], *extra: str) -> list[str]:
    run.main(["--cli", "x", "--work", str(tmp_path / "w"), "--questions", str(TINY), "--window", "4096", "--dry-run", "--allow-revealing-path", *extra])
    return capsys.readouterr().out.splitlines()


def test_reference_arms_have_no_mode_so_they_run_once_as_mode_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """5 tiny questions: margin x 2 modes = 10, floor 5, oracle 5, paper-oracle 5; the reference arms are not repeated for Mode 2."""
    lines = plan(tmp_path, capsys, "--mode", "1", "--mode", "2", "--arm", "margin", "--arm", "floor", "--arm", "oracle", "--arm", "paper-oracle")
    assert lines[0] == "25 runs, 0 finished, 25 to do"
    would = [x for x in lines if x.startswith("would run")]
    assert sum(" arm margin " in x for x in would) == 10
    assert all(" mode 1 " in x for x in would if " arm margin " not in x) and sum(" arm floor " in x for x in would) == 5


def test_subset_file_selects_the_questions(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    subset = tmp_path / "subset.json"
    subset.write_text(json.dumps({"ids": ["q2", "q5"]}), encoding="utf-8")
    lines = plan(tmp_path, capsys, "--mode", "1", "--arm", "floor", "--subset", str(subset))
    assert lines[0] == "2 runs, 0 finished, 2 to do" and [x.split()[2] for x in lines[1:]] == ["q2", "q5"]


def test_real_server_command_lines_are_the_plans_and_never_a_live_port() -> None:
    chat = servers.real_chat_argv(Path("/m/qwen.gguf"), 53001, 16384)
    assert chat[chat.index("-c") + 1] == "16384" and chat[chat.index("--seed") + 1] == "20261217"
    assert chat[chat.index("--tools") + 1] == "read_file,file_glob_search,grep_search" and "--no-reasoning-preserve" in chat
    assert chat[chat.index("--cache-ram") + 1] == "0"  # the plan's determinism flag (section 4): no host prompt cache between requests
    summary = servers.real_summary_argv(Path("/m/gemma.gguf"), 53002)
    assert summary[summary.index("-c") + 1] == "32768" and summary[summary.index("--temp") + 1] == "0"
    refuse_live_argv(chat)
    refuse_live_argv(summary)
    assert set(LIVE_PORTS) == {8123, 8124, 6026, 8888}


def test_the_sha256_of_a_model_file_is_read_once(tmp_path: Path) -> None:
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF" + b"x" * 1000)
    cache = tmp_path / "cache.json"
    first = servers.sha256_cached(model, cache)
    cache.write_text(json.dumps({k: "from-cache" for k in json.loads(cache.read_text(encoding="utf-8"))}), encoding="utf-8")
    assert servers.sha256_cached(model, cache) == "from-cache" and len(first) == 64


@pytest.mark.needs_margin
def test_a_page_summary_is_shown_in_the_index_but_is_not_searchable(tmp_path: Path) -> None:
    """Plan 2d, open point: with background jobs ON a page summary exists at question time. It is listed in `notebook_index` but the ranked search reads the
    pages only, so a word that is only in a summary finds nothing. (The decision that follows from it is the plan's, not this test's.)"""
    margin.use_chatstore()  # Margin's own notebook code, read from $MARGIN_REPO
    from chatstore.chatdirs import ChatDirs
    from chatstore.notebook import Notebook

    notebook = Notebook(ChatDirs.at(tmp_path))
    messages = [
        {"id": f"m{n}", "role": role, "content": text, "timestamp": 1_700_000_000_000 + n * 1000}
        for n, (role, text) in enumerate(
            [("user", "Tell me about harbours."), ("assistant", "Harbours shelter boats."), ("user", "And lighthouses?"), ("assistant", "They guide ships.")]
        )
    ]
    notebook.sync("c-1", messages)
    assert notebook.summarize_pending("c-1", lambda _page: "zebracorn migration notes", 3)["summarized"] == 1
    assert "zebracorn" in notebook.index("c-1")
    assert notebook.search("c-1", "zebracorn") == []
    assert [hit["page"] for hit in notebook.search("c-1", "harbours")] == [1]
