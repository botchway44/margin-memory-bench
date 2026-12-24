"""The build provenance in the config hash and the machine notes in run.json (offline: scripted commands, a fake margin-cli, no node, no model)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from margin_bench.e2e import buildinfo, run
from margin_bench.e2e.results import ConfigMismatch

from .fakecli_helpers import drive, question, write_questions


def scripted(answers: dict[str, str]):
    def runner(cmd: Sequence[str]) -> str:
        return answers.get(" ".join(cmd[3:]) if cmd[0] == "git" else " ".join(cmd), "")

    return runner


def git(folder: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(folder), "-c", "user.name=t", "-c", "user.email=t@example.org", *args], check=True, capture_output=True)


def test_bench_git_against_a_real_repository_ignores_ignored_files_and_sees_untracked_and_edited_ones(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("a = 1\n", encoding="utf-8")
    (tmp_path / ".gitignore").write_text(".venv/\n", encoding="utf-8")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "one")
    clean = buildinfo.bench_git(tmp_path)
    assert clean["bench_dirty"] is False and len(str(clean["bench_commit"])) == 40
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "lib.py").write_text("ignored", encoding="utf-8")
    assert buildinfo.bench_git(tmp_path)["bench_dirty"] is False
    (tmp_path / "src" / "x.py").write_text("x = 1\n", encoding="utf-8")
    assert buildinfo.bench_git(tmp_path)["bench_dirty"] is True
    (tmp_path / "src" / "x.py").unlink()
    (tmp_path / "src" / "a.py").write_text("a = 2\n", encoding="utf-8")
    assert buildinfo.bench_git(tmp_path)["bench_dirty"] is True
    assert buildinfo.bench_git(tmp_path / "nowhere", scripted({})) == {"bench_commit": "unknown", "bench_dirty": None}


def test_the_margin_checkout_dirty_flag(tmp_path: Path) -> None:
    (tmp_path / "store").mkdir()
    (tmp_path / "store" / "m.py").write_text("m = 1\n", encoding="utf-8")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "one")
    assert buildinfo.margin_state(tmp_path) == {"margin_dirty": False}
    (tmp_path / "store" / "m.py").write_text("m = 2\n", encoding="utf-8")
    assert buildinfo.margin_state(tmp_path) == {"margin_dirty": True}
    assert buildinfo.margin_state(None) == {"margin_dirty": None}


def test_the_benchmark_source_hash_ignores_files_outside_src_and_dotfiles_but_not_code(tmp_path: Path) -> None:
    src = tmp_path / "src" / "margin_bench"
    src.mkdir(parents=True)
    (src / "a.py").write_text("a = 1\n", encoding="utf-8")
    (tmp_path / "uv.lock").write_text("lock", encoding="utf-8")
    first = buildinfo.bench_source(tmp_path)
    (tmp_path / "NOTES.md").write_text("a notes file", encoding="utf-8")
    (src / ".DS_Store").write_text("noise", encoding="utf-8")
    assert buildinfo.bench_source(tmp_path) == first
    (src / "a.py").write_text("a = 2\n", encoding="utf-8")
    assert buildinfo.bench_source(tmp_path)["bench_src_sha256"] != first["bench_src_sha256"]
    (tmp_path / "uv.lock").write_text("other", encoding="utf-8")
    assert buildinfo.bench_source(tmp_path)["uv_lock_sha256"] != first["uv_lock_sha256"]


def make_build(root: Path, body: str = "console.log(1)") -> Path:
    dist = root / "ui" / "apps" / "margin-cli" / "dist"
    dist.mkdir(parents=True)
    (dist / "bin.js").write_text(body, encoding="utf-8")
    (dist / "cli.js").write_text("export const DEFAULT_MAX_TURNS = 50;\n", encoding="utf-8")
    for lib in ("agent-core", "harness"):
        (root / "ui" / "lib" / lib / "dist").mkdir(parents=True)
        (root / "ui" / "lib" / lib / "dist" / "index.js").write_text(lib, encoding="utf-8")
    return dist / "bin.js"


def test_cli_build_hashes_bin_and_every_dist_tree_and_reads_max_turns(tmp_path: Path) -> None:
    cli = make_build(tmp_path)
    got = buildinfo.cli_build(cli, "node", scripted({"node -v": "v24.1.0"}))
    assert got["cli_bin_sha256"] == hashlib.sha256(b"console.log(1)").hexdigest()
    assert got["node"] == "v24.1.0" and got["max_turns"] == 50
    assert {got["cli_dist_sha256"], got["agent_core_dist_sha256"], got["harness_dist_sha256"]}.isdisjoint({"absent"})
    (tmp_path / "ui" / "lib" / "harness" / "dist" / "index.js").write_text("changed", encoding="utf-8")
    assert buildinfo.cli_build(cli, "node", scripted({}))["harness_dist_sha256"] != got["harness_dist_sha256"]


def test_a_rebuilt_dist_changes_the_tree_hash_and_pycache_does_not(tmp_path: Path) -> None:
    (tmp_path / "a.js").write_text("one", encoding="utf-8")
    first = buildinfo.tree_sha256(tmp_path)
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "x.pyc").write_text("noise", encoding="utf-8")
    assert buildinfo.tree_sha256(tmp_path) == first
    (tmp_path / "a.js").write_text("two", encoding="utf-8")
    assert buildinfo.tree_sha256(tmp_path) != first
    assert buildinfo.tree_sha256(tmp_path / "missing") == "absent"


def test_request_fields_keep_the_sampling_and_reasoning_settings_and_drop_the_text(tmp_path: Path) -> None:
    dump = tmp_path / "req-0"
    dump.mkdir()
    (dump / "request-002.json").write_text(json.dumps({"messages": ["secret"], "tools": [1], "reasoning_format": "auto", "temperature": 0, "seed": 7}), encoding="utf-8")
    (dump / "request-001.json").write_text(json.dumps({"messages": ["secret"], "tools": [1], "reasoning_format": "auto", "reasoning_control": True, "temperature": 0, "seed": 7}), encoding="utf-8")
    first = buildinfo.first_request(dump)
    assert first is not None and first.name == "request-001.json"
    assert buildinfo.request_fields(first) == {"reasoning_control": True, "reasoning_format": "auto", "seed": 7, "temperature": 0}
    assert buildinfo.first_request(tmp_path / "nope") is None


def test_the_machine_notes_name_the_os_and_the_gpu_memory_limit() -> None:
    assert buildinfo.machine_notes(scripted({"sw_vers -productVersion": "27.3", "sysctl -n iogpu.wired_limit_mb": "40960"})) == {"macos": "27.3", "iogpu_wired_limit_mb": "40960"}
    assert buildinfo.machine_notes(scripted({})) == {"macos": "unknown", "iogpu_wired_limit_mb": "unknown"}


def test_run_json_config_carries_the_build_and_notes_carry_the_machine_and_request_fields(tmp_path: Path) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096") == 0
    document = json.loads((tmp_path / "work" / "run.json").read_text(encoding="utf-8"))
    config = document["config"]
    for key in ("bench_src_sha256", "uv_lock_sha256", "margin_dirty", "cli_bin_sha256", "cli_dist_sha256", "agent_core_dist_sha256", "harness_dist_sha256", "node", "max_turns"):
        assert key in config, key
    assert {"macos", "iogpu_wired_limit_mb", "bench_commit", "bench_dirty", "node_path"} <= set(document["notes"]["machine"])
    assert "bench_commit" not in config and "bench_dirty" not in config
    fields = document["notes"]["request_fields"]["margin"]
    assert isinstance(fields, dict) and "messages" not in fields and "tools" not in fields


def test_resuming_after_the_benchmark_source_changed_is_refused_and_names_the_setting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    monkeypatch.setattr(buildinfo, "bench_source", lambda *_a, **_k: {"bench_src_sha256": "aaa", "uv_lock_sha256": "l"})
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096") == 0
    monkeypatch.setattr(buildinfo, "bench_source", lambda *_a, **_k: {"bench_src_sha256": "bbb", "uv_lock_sha256": "l"})
    with pytest.raises(ConfigMismatch, match="differing settings: bench_src_sha256"):
        drive(tmp_path, qs, "--mode", "1", "--window", "4096")


def test_a_new_commit_or_a_dirty_checkout_alone_does_not_block_a_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    monkeypatch.setattr(buildinfo, "bench_git", lambda *_a, **_k: {"bench_commit": "aaa", "bench_dirty": False})
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096") == 0
    monkeypatch.setattr(buildinfo, "bench_git", lambda *_a, **_k: {"bench_commit": "bbb", "bench_dirty": True})
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096") == 0


def test_a_dirty_margin_checkout_is_refused_on_resume_and_only_the_max_turns_changing_is_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    real = buildinfo.cli_build
    monkeypatch.setattr(run.buildinfo, "cli_build", lambda cli, node="node", runner=buildinfo.run_text: {**real(cli, node, runner), "max_turns": 50})
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096") == 0
    monkeypatch.setattr(run.buildinfo, "cli_build", lambda cli, node="node", runner=buildinfo.run_text: {**real(cli, node, runner), "max_turns": 200})
    with pytest.raises(ConfigMismatch, match="differing settings: max_turns"):
        drive(tmp_path, qs, "--mode", "1", "--window", "4096")
    monkeypatch.setattr(run.buildinfo, "cli_build", lambda cli, node="node", runner=buildinfo.run_text: {**real(cli, node, runner), "max_turns": 50})
    monkeypatch.setattr(buildinfo, "margin_state", lambda *_a, **_k: {"margin_dirty": True})
    with pytest.raises(ConfigMismatch, match="margin_dirty"):
        drive(tmp_path, qs, "--mode", "1", "--window", "4096")


def test_expect_max_turns_refuses_a_wrong_limit_and_is_recorded_when_right(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    real = buildinfo.cli_build
    monkeypatch.setattr(run.buildinfo, "cli_build", lambda cli, node="node", runner=buildinfo.run_text: {**real(cli, node, runner), "max_turns": 50})
    with pytest.raises(SystemExit, match="turn limit is 50"):
        drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--expect-max-turns", "200")
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096", "--expect-max-turns", "50") == 0
    assert json.loads((tmp_path / "work" / "run.json").read_text(encoding="utf-8"))["config"]["expect_max_turns"] == 50


def test_a_real_run_needs_the_checkout_layout_and_a_short_path_does_not_crash(tmp_path: Path) -> None:
    with pytest.raises(buildinfo.BuildLayoutError):
        buildinfo.check_layout(Path("bin.js"))
    with pytest.raises(buildinfo.BuildLayoutError):
        buildinfo.check_layout(make_build(tmp_path / "a").parent / "other.js")
    assert buildinfo.check_layout(make_build(tmp_path / "ok")) == (tmp_path / "ok" / "ui").resolve()
    assert buildinfo.cli_build(Path("bin.js"), "node", scripted({}))["cli_bin_sha256"] == "absent"  # a short path: no IndexError


def test_the_embedding_sha_is_recorded_for_real_runs_and_absent_when_the_file_is_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = tmp_path / "bge.gguf"
    model.write_bytes(b"model")

    class Spec:
        def __init__(self, path: Path) -> None:
            self.file = path

        def path(self) -> Path:
            return self.file

    monkeypatch.setattr(run, "MODELS", {run.HYBRID_MODEL: Spec(model)})
    monkeypatch.setattr(run.serversmod, "default_hash_cache", lambda: tmp_path / "cache.json")
    assert run.embedding_sha256() == hashlib.sha256(b"model").hexdigest()
    monkeypatch.setattr(run, "MODELS", {run.HYBRID_MODEL: Spec(tmp_path / "missing.gguf")})
    assert run.embedding_sha256() == "absent"


def test_a_rebuilt_margin_dist_or_another_node_is_refused_on_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096") == 0
    real = buildinfo.cli_build
    monkeypatch.setattr(run.buildinfo, "cli_build", lambda cli, node="node", runner=buildinfo.run_text: {**real(cli, node, runner), "cli_bin_sha256": "rebuilt"})
    with pytest.raises(ConfigMismatch):
        drive(tmp_path, qs, "--mode", "1", "--window", "4096")
    monkeypatch.setattr(run.buildinfo, "cli_build", lambda cli, node="node", runner=buildinfo.run_text: {**real(cli, node, runner), "node": "v99"})
    with pytest.raises(ConfigMismatch):
        drive(tmp_path, qs, "--mode", "1", "--window", "4096")


def real_args(tmp_path: Path, qs: Path) -> list[str]:
    chat, summary = tmp_path / "q.gguf", tmp_path / "s.gguf"
    chat.write_bytes(b"x")
    summary.write_bytes(b"x")
    return ["--cli", "x", "--work", str(tmp_path / "w"), "--questions", str(qs), "--mode", "1", "--window", "4096", "--servers", "real", "--qwen", str(chat), "--summary-model", str(summary), "--allow-revealing-path"]


def test_a_real_run_with_a_cli_outside_the_checkout_layout_is_refused_before_anything_starts(tmp_path: Path) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    with pytest.raises(SystemExit, match="refused to start: .* is not <margin checkout>"):
        run.main(real_args(tmp_path, qs))
    assert not (tmp_path / "w" / "run.json").exists()


def test_a_real_run_that_cannot_read_the_turn_limit_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    monkeypatch.setattr(buildinfo, "check_layout", lambda _cli: tmp_path)
    with pytest.raises(SystemExit, match="DEFAULT_MAX_TURNS could not be read"):
        run.main(real_args(tmp_path, qs))
    assert not (tmp_path / "w" / "run.json").exists()
