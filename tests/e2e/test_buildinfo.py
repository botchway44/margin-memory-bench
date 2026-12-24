"""The build provenance in the config hash and the machine notes in run.json (offline: scripted commands, a fake margin-cli, no node, no model)."""

from __future__ import annotations

import hashlib
import json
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


def test_bench_state_reports_the_commit_and_whether_the_tree_is_dirty() -> None:
    clean = buildinfo.bench_state(Path("/x"), scripted({"rev-parse HEAD": "abc123", "status --porcelain": ""}))
    dirty = buildinfo.bench_state(Path("/x"), scripted({"rev-parse HEAD": "abc123", "status --porcelain": " M src/a.py"}))
    assert clean == {"bench_commit": "abc123", "bench_dirty": False}
    assert dirty == {"bench_commit": "abc123", "bench_dirty": True}
    assert buildinfo.bench_state(Path("/x"), scripted({})) == {"bench_commit": "unknown", "bench_dirty": None}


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
    for key in ("bench_commit", "bench_dirty", "cli_bin_sha256", "cli_dist_sha256", "agent_core_dist_sha256", "harness_dist_sha256", "node", "max_turns"):
        assert key in config, key
    assert set(document["notes"]["machine"]) == {"macos", "iogpu_wired_limit_mb"}
    fields = document["notes"]["request_fields"]["margin"]
    assert isinstance(fields, dict) and "messages" not in fields and "tools" not in fields


def test_resuming_after_the_benchmark_tree_changed_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    monkeypatch.setattr(buildinfo, "bench_state", lambda *_a, **_k: {"bench_commit": "aaa", "bench_dirty": False})
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096") == 0
    monkeypatch.setattr(buildinfo, "bench_state", lambda *_a, **_k: {"bench_commit": "bbb", "bench_dirty": False})
    with pytest.raises(ConfigMismatch):
        drive(tmp_path, qs, "--mode", "1", "--window", "4096")
    monkeypatch.setattr(buildinfo, "bench_state", lambda *_a, **_k: {"bench_commit": "aaa", "bench_dirty": True})
    with pytest.raises(ConfigMismatch):
        drive(tmp_path, qs, "--mode", "1", "--window", "4096")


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


def test_the_module_is_wired_into_run() -> None:
    assert run.buildinfo is buildinfo
