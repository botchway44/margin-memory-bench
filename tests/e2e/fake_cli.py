"""A stand-in for margin-cli, run as `python fake_cli.py <command> ...` (the tests pass `--node <python> --cli <this file>`). No node, no model, no network.

It models what the adapter relies on and nothing else: a throwaway store kept in `<cwd>/fake-store-<port>.json`, the chats `seed`/`ingest` make (a chat that does not
exist yet lands in `--workspace NAME`, or is loose; an existing chat stays where it is), and an `ask` whose `search_chats` looks ONLY inside the asking chat's own
workspace (a loose chat sees only itself), as the real store does. The answer is `found: <message>` when a message in scope holds the word `needle`, else `not found`.

Switches for tests (environment): FAKE_CLI_FAIL_FILE = a path to a file holding a count; while it is above 0 an `ask` whose question holds `FAILME` uses one up and exits 1 with 'error: Compute error' and no answer.
FAKE_CLI_NO_ANSWER_EXIT0 = 1: an `ask` of a `FAILME` question exits 0 but prints no answer event. FAKE_CLI_IGNORED = 1: `ask` prints a `setting_ignored` event.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import sys
import time
from pathlib import Path


def say(event: dict[str, object]) -> None:
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()


def option(args: list[str], name: str, default: str = "") -> str:
    return args[args.index(name) + 1] if name in args else default


def store_file(url: str) -> Path:
    return Path.cwd() / f"fake-store-{url.rsplit(':', 1)[1].strip('/')}.json"


def load(url: str) -> dict[str, dict[str, object]]:
    path = store_file(url)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def save(url: str, chats: dict[str, dict[str, object]]) -> None:
    store_file(url).write_text(json.dumps(chats), encoding="utf-8")


def stack(args: list[str]) -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    say({"event": "info", "data": {"url": url, "dataDir": str(Path.cwd() / f"fake-data-{port}"), "pid": os.getpid()}})
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    while True:
        time.sleep(0.2)


def chat_messages(chats: dict[str, dict[str, object]], conv: str) -> list[str]:
    value = chats[conv]["messages"]
    return [str(x) for x in value] if isinstance(value, list) else []


def seed(args: list[str]) -> int:
    url = option(args, "--store")
    chats = load(url)
    for line in Path(option(args, "--file")).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        chats.setdefault(row["id"], {"workspace": row.get("workspace"), "messages": []})
    save(url, chats)
    say({"event": "info", "seeded": len(chats)})
    return 0


def ingest(args: list[str]) -> int:
    url, conv = option(args, "--store"), option(args, "--conv")
    chats = load(url)
    chat = chats.setdefault(conv, {"workspace": option(args, "--workspace") or None, "messages": []})
    messages = chat["messages"]
    assert isinstance(messages, list)
    for line in Path(option(args, "--file")).read_text(encoding="utf-8").splitlines():
        messages.append(json.loads(line)["content"])
    save(url, chats)
    say({"event": "run_end", "exit": "complete", "compactionFailed": 0})
    return 0


def should_fail() -> bool:
    """FAKE_CLI_FAIL_FILE names a file holding a count: while it is above 0 each FAILME ask uses one up and fails."""
    path = os.environ.get("FAKE_CLI_FAIL_FILE")
    if not path or not Path(path).is_file():
        return False
    left = int(Path(path).read_text(encoding="utf-8").strip() or "0")
    if left <= 0:
        return False
    Path(path).write_text(str(left - 1), encoding="utf-8")
    return True


def ask(args: list[str]) -> int:
    url, conv, question = option(args, "--store"), option(args, "--conv"), option(args, "--question")
    chats = load(url)
    chats.setdefault(conv, {"workspace": option(args, "--workspace") or None, "messages": []})
    save(url, chats)
    say({"event": "run_start", "versions": {"cli": "fake"}})
    if os.environ.get("FAKE_CLI_IGNORED") == "1":
        say({"event": "setting_ignored", "setting": "temperature", "value": 0, "why": "fake"})
    if "FAILME" in question and should_fail():
        if os.environ.get("FAKE_CLI_NO_ANSWER_EXIT0") == "1":
            say({"event": "run_end", "exit": "error", "compactionFailed": 0})
            return 0
        sys.stderr.write("error: Compute error\n")
        say({"event": "run_end", "exit": "error", "compactionFailed": 0})
        return 1
    workspace = chats[conv]["workspace"]
    scope = [c for c, chat in chats.items() if c == conv or (workspace is not None and chat["workspace"] == workspace)]
    hits = [m for c in scope for m in chat_messages(chats, c) if "needle" in m]
    say({"event": "tool_call", "id": "t1", "name": "search_chats", "arguments": "{}"})
    say({"event": "tool_result", "id": "t1", "chars": sum(len(h) for h in hits), "isError": False, "refused": False})
    say({"event": "answer", "text": f"found: {hits[0]}" if hits else "not found", "promptN": 10, "predictedN": 2})
    say({"event": "run_end", "exit": "complete", "compactionFailed": 0})
    return 0


def main() -> int:
    command, args = sys.argv[1], sys.argv[2:]
    handlers = {"stack": stack, "seed": seed, "ingest": ingest, "ask": ask}
    return handlers[command](args)


if __name__ == "__main__":
    raise SystemExit(main())
