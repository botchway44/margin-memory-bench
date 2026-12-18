"""The tool set of the ask phase, as one recorded setting.

margin-cli offers its v1 tools (notebook, `output_read`, `search_chats`, `get_datetime`, and the three file tools it takes from llama-server's `--tools`). The plan (section 3,
"Tool policy for every arm") keeps v1 and the three READ-ONLY file tools, so those are the default. `ask` on an existing chat resolves file paths against the working folder written at feed
time (the fed store's own folder), not against the per-arm copy; reading there is harmless (both arms see the same bytes), writing there would change the store every arm is compared against.
So a write or shell tool is refused before anything starts (`check_read_only`), and the effective tools of each arm are written to `run.json` (`config.ask_tools`).
"""

from __future__ import annotations

from collections.abc import Sequence

from . import arms as armsmod

DEFAULT = ("read_file", "file_glob_search", "grep_search")
FORBIDDEN_PARTS = ("write", "edit", "patch", "shell", "bash", "exec", "command", "delete", "remove")


class ToolsRefused(RuntimeError):
    """The effective tool set could write, which could change the shared fed store."""


def parse(text: str) -> tuple[str, ...]:
    """`--chat-tools read_file,grep_search`; `none` or an empty string means no file tools at all."""
    return () if text.strip() in ("", "none") else tuple(t.strip() for t in text.split(",") if t.strip())


def check_read_only(llama_tools: Sequence[str], cli_flags: Sequence[str]) -> None:
    bad = [t for t in llama_tools if any(part in t.lower() for part in FORBIDDEN_PARTS)]
    if bad:
        raise ToolsRefused(f"the ask phase must not offer a write or shell tool ({', '.join(bad)}): an ask could write into the shared fed store")
    if "files-write" in cli_flags:
        raise ToolsRefused("margin-cli `--tools files-write` is refused: an ask could write into the shared fed store")


def record(llama_tools: Sequence[str], arms: Sequence[str]) -> dict[str, object]:
    """Per arm: the llama-server tools, the margin-cli tool group and the extra ask flags that change the tools."""
    return {arm: {"llama_server": list(llama_tools), "margin_cli": "v1", "margin_cli_flags": armsmod.ask_flags(arm)} for arm in arms}
