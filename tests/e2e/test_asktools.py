"""The ask phase's tool set is a recorded setting, and a write tool is refused before anything starts (an ask must never write into the shared fed store)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from margin_bench.e2e import asktools, servers

from .fakecli_helpers import drive, question, write_questions

ARGS = ("--mode", "1", "--window", "4096")


def test_the_default_is_the_plans_three_read_only_file_tools() -> None:
    assert asktools.DEFAULT == ("read_file", "file_glob_search", "grep_search")
    asktools.check_read_only(asktools.DEFAULT, [])


@pytest.mark.parametrize("name", ["write_file", "edit_file", "apply_patch", "bash", "shell_exec", "run_command"])
def test_a_write_or_shell_tool_is_refused(name: str) -> None:
    with pytest.raises(asktools.ToolsRefused, match=name):
        asktools.check_read_only(("read_file", name), [])


def test_the_files_write_flag_of_margin_cli_is_refused() -> None:
    with pytest.raises(asktools.ToolsRefused, match="files-write"):
        asktools.check_read_only(asktools.DEFAULT, ["--tools", "files-write"])


@pytest.mark.parametrize(
    "flags",
    [
        ["--tools=files-write"],
        ["--tools", "v1,files-write"],
        ["--tools=v1,files-write"],
        ["--tools", "shell"],
        ["--tools=shell"],
        ["--tools", "v1,shell"],
        ["--tools", "files-write,shell"],
        ["--tools", "FILES-WRITE"],
        ["--tools"],
    ],
)
def test_every_spelling_of_a_margin_cli_tools_group_beyond_v1_is_refused(flags: list[str]) -> None:
    with pytest.raises(asktools.ToolsRefused):
        asktools.check_read_only(asktools.DEFAULT, flags)


@pytest.mark.parametrize("flags", [[], ["--no-search-chats"], ["--tools", "v1"], ["--tools=v1"]])
def test_the_plain_v1_group_and_unrelated_flags_are_accepted(flags: list[str]) -> None:
    asktools.check_read_only(asktools.DEFAULT, flags)


def test_a_run_with_a_write_tool_refuses_to_start(tmp_path: Path) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    with pytest.raises(SystemExit, match="write_file"):
        drive(tmp_path, qs, *ARGS, "--chat-tools", "read_file,write_file")
    assert not (tmp_path / "work" / "stores").exists()


def test_the_tools_of_every_arm_are_recorded_in_run_json(tmp_path: Path) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, *ARGS, "--arm", "margin", "--arm", "floor", "--chat-tools", "read_file") == 0
    config = json.loads((tmp_path / "work" / "run.json").read_text(encoding="utf-8"))["config"]
    assert config["ask_tools"]["margin"]["llama_server"] == ["read_file"] and config["ask_tools"]["floor"]["margin_cli_flags"] == ["--no-search-chats"]
    assert config["ask_tools"]["margin"]["margin_cli"] == "v1"


def test_the_chat_server_gets_exactly_the_tools_asked_for() -> None:
    argv = servers.real_chat_argv(Path("/m/q.gguf"), 53001, 4096, ("read_file",))
    assert argv[argv.index("--tools") + 1] == "read_file"
    assert "--tools" not in servers.real_chat_argv(Path("/m/q.gguf"), 53001, 4096, ())
