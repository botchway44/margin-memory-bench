"""Provenance in run.json, in the result files and in the verdicts (offline: fake model shards, a fake llama-server script, no model)."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path

import pytest

from margin_bench.e2e import judge_run, provenance
from margin_bench.e2e.judge_fake import ScriptedJudge
from margin_bench.e2e.testing import TINY

from .fakecli_helpers import drive, question, result, write_questions
from .test_judge_batch import ITEMS, REPLIES, make_work


def prompt_of(body: dict[str, object]) -> str:
    messages = body["messages"]
    assert isinstance(messages, list)
    first = messages[0]
    assert isinstance(first, dict)
    return str(first["content"])


def shards(folder: Path) -> Path:
    for n, body in enumerate((b"aaa", b"bbbb", b"ccccc"), start=1):
        (folder / f"Q-0000{n}-of-00003.gguf").write_bytes(body)
    return folder / "Q-00001-of-00003.gguf"


def test_every_shard_is_hashed_not_only_the_first(tmp_path: Path) -> None:
    got = provenance.model_shas(shards(tmp_path), tmp_path / "cache.json")
    assert got == {f"Q-0000{n}-of-00003.gguf": hashlib.sha256(body).hexdigest() for n, body in enumerate((b"aaa", b"bbbb", b"ccccc"), start=1)}


def test_the_llama_server_path_and_version_are_recorded(tmp_path: Path) -> None:
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\necho 'version: 1 (fake build)' >&2\n", encoding="utf-8")
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    info = provenance.llama_server_info(which=lambda name: str(binary) if name == "llama-server" else None)
    assert info["path"] == str(binary.resolve()) and info["version"] == "version: 1 (fake build)"
    assert provenance.llama_server_info(which=lambda _name: None) == {"path": "not found", "version": "not found"}


def test_the_dataset_hash_and_the_longmemeval_source_are_recorded(tmp_path: Path) -> None:
    info = provenance.dataset_info(TINY, tmp_path / "c.json")
    assert info["sha256"] == hashlib.sha256(TINY.read_bytes()).hexdigest() and "9e0b455f" in info["source"]


def test_run_json_and_every_result_file_carry_the_dataset_and_the_ignored_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLI_IGNORED", "1")
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, "--mode", "1", "--window", "4096") == 0
    config = json.loads((tmp_path / "work" / "run.json").read_text(encoding="utf-8"))["config"]
    expected = hashlib.sha256(qs.read_bytes()).hexdigest()
    assert config["dataset"]["sha256"] == expected
    got = result(tmp_path / "work", "qa")
    versions = got["versions"]
    assert isinstance(versions, dict) and versions["dataset"]["sha256"] == expected and "9e0b455f" in versions["dataset"]["source"] and "llama_server" in versions
    assert got["settings_ignored"] == [{"setting": "temperature", "value": 0, "why": "fake"}]


def test_every_verdict_carries_the_judge_model_shas_and_the_prompt_sha(tmp_path: Path) -> None:
    work = make_work(tmp_path / "work")
    model = shards(tmp_path)
    with ScriptedJudge(REPLIES) as server:
        assert judge_run.main(["--work", str(work), "--judge-url", server.url, "--questions", str(TINY), "--judge-model", str(model)]) == 0
        prompts = [prompt_of(b) for b in server.requests]
    verdicts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((work / "judged").rglob("*.json"))]
    assert len(verdicts) == len(ITEMS)
    assert all(v["judge_model_sha256"] == provenance.model_shas(model, tmp_path / "x.json") for v in verdicts)
    assert {v["prompt_sha256"] for v in verdicts} == {hashlib.sha256(p.encode()).hexdigest() for p in prompts}
    assert os.path.exists(model)
