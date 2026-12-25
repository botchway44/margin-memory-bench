"""A stand-in for margin-cli, run as `python fake_cli.py <command> ...` (the tests pass `--node <python> --cli <this file>`). No node, no model, no network.

It models what the adapter relies on and nothing else. `stack [--data-dir D] [--keep]` makes a throwaway store (the chats live in `D/store.json`; the port is registered
under $FAKE_CLI_REGISTRY so the later commands, which get only `--store URL`, find D). `seed` and `ingest` make chats (a chat that does not exist yet lands in `--workspace NAME`,
or is loose; an existing chat stays where it is). `snapshot --data-dir SRC --to DST` copies a STOPPED store (refuses a live one or a DST that is not empty). `ask` looks for the word
`needle` with a `search_chats` that sees ONLY the asking chat's own workspace (a loose chat sees only itself), as the real store does; the answer is `found: <message>` or `not found`.

Every command is appended to $FAKE_CLI_LOG (one JSON line: command and store folder) when that is set.
Switches for tests (environment): FAKE_CLI_FAIL_FILE = a path to a file holding a count; while it is above 0 an `ask` whose question holds `FAILME` uses one up and exits 1 with
'error: Compute error' and no answer. FAKE_CLI_NO_ANSWER_EXIT0 = 1 makes that failure exit 0 with no answer event. FAKE_CLI_IGNORED = 1: `ask` prints a `setting_ignored` event.
FAKE_CLI_ASKED = 1: `ask` appends an `ASKED:` line to its store (the isolation test); every `ask` is logged with the ASKED lines its store already held and the chat's cwd. `ask --dump-requests D` writes request-001.json (the chat's
feed-time working directory note, as the real one does) and prints a `request` event with its sha256.
FAKE_CLI_END_EARLY = turn_limit|loop|stalled: `ask` ends with that run_end exit and exit code 1 (like margin-cli after a stop the model caused); the answer event carries the last text with `final` false
(FAKE_CLI_END_EARLY_NO_TEXT = 1: no answer event at all; FAKE_CLI_EARLIER_RUN_END = word: an extra run_end with that exit comes first). Only questions holding `ENDEARLY` are affected.
FAKE_CLI_FAIL_INGEST = a path to a count file: while above 0 an `ingest` uses one up and exits 1.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import socket
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MARKER = ".margin-cli-data"


def say(event: dict[str, object]) -> None:
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()


def option(args: list[str], name: str, default: str = "") -> str:
    return args[args.index(name) + 1] if name in args else default


def registry() -> Path:
    folder = Path(os.environ.get("FAKE_CLI_REGISTRY") or (Path(os.environ.get("TMPDIR", "/tmp")) / "fake-cli-registry"))
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def log(command: str, folder: Path | None, args: list[str] | None = None, **extra: object) -> None:
    path = os.environ.get("FAKE_CLI_LOG")
    if path:
        entry: dict[str, object] = {"command": command, "store": str(folder) if folder else None}
        if args is not None:  # a `stack` records what the store would have started with: the search mode from the environment and the embedding url argument
            entry.update({"search": os.environ.get("MARGIN_SEARCH"), "embedding_url": option(args, "--embedding-url"), "argv": args})
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({**entry, **extra}) + "\n")


def store_dir(url: str) -> Path:
    return Path((registry() / f"port-{url.rsplit(':', 1)[1].strip('/')}").read_text(encoding="utf-8"))


def load(folder: Path) -> dict[str, dict[str, object]]:
    path = folder / "store.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def save(folder: Path, chats: dict[str, dict[str, object]]) -> None:
    (folder / "store.json").write_text(json.dumps(chats), encoding="utf-8")


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def chat_model_idle(url: str) -> bool:
    """The store's idle probe: GET <chat model>/slots; a model it cannot reach (or no --model) counts as busy."""
    if not url:
        return False
    try:
        with urllib.request.urlopen(f"{url}/slots", timeout=5) as reply:
            return all(slot.get("is_processing") is False for slot in json.loads(reply.read()))
    except (OSError, ValueError):
        return False


def serve_background_jobs(model_url: str) -> int:
    """`stack --background-jobs on`: the store's two routes the drain uses, with a backlog (FAKE_CLI_PENDING pages, 3 a call, FAKE_CLI_TREE_POLLS polls of a working tree). Pages are summarized
    only while the chat model is idle (as the real store); FAKE_CLI_NEVER_DRAIN=1 keeps them pending forever. Returns the port."""
    state = {"pending": int(os.environ.get("FAKE_CLI_PENDING", "5")), "tree": int(os.environ.get("FAKE_CLI_TREE_POLLS", "2"))}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def reply(self, body: dict[str, object]) -> None:
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("content-length") or 0))
            if self.path.startswith("/api/notebook/summarize"):
                if os.environ.get("FAKE_CLI_ASK_CHAT") == "1" and model_url:  # a store that (wrongly) asks the chat model to write
                    try:
                        urllib.request.urlopen(urllib.request.Request(f"{model_url}/v1/chat/completions", data=b"{}", method="POST"), timeout=5)
                    except OSError:
                        pass
                if not chat_model_idle(model_url):
                    self.reply({"summarized": 0, "pending": None, "failed": False, "skipped": "the chat model is busy or not reachable"})
                    return
                if os.environ.get("FAKE_CLI_NEVER_DRAIN") != "1":
                    state["pending"] = max(0, state["pending"] - 3)
                self.reply({"summarized": 3, "pending": state["pending"], "failed": False})
            else:
                started = state["tree"] > 0
                self.reply({"nodes": 3, "groups": 0, "started": started})

        def do_GET(self) -> None:
            state["tree"] = max(0, state["tree"] - 1)
            self.reply({"nodes": [], "working": state["tree"] > 0})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return int(server.server_address[1])


def stack(args: list[str]) -> int:
    if option(args, "--background-jobs") == "on":
        port = serve_background_jobs(option(args, "--model"))
    else:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
    folder = Path(option(args, "--data-dir") or Path.cwd() / f"fake-data-{port}")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / MARKER).write_text("fake", encoding="utf-8")
    (folder / "stack.pid").write_text(str(os.getpid()), encoding="utf-8")
    (registry() / f"port-{port}").write_text(str(folder), encoding="utf-8")
    log("stack", folder, args)
    say({"event": "info", "data": {"url": f"http://127.0.0.1:{port}", "dataDir": str(folder), "pid": os.getpid()}})

    def stop(*_: object) -> None:
        (folder / "stack.pid").unlink(missing_ok=True)
        if "--keep" not in args and not option(args, "--data-dir"):
            shutil.rmtree(folder, ignore_errors=True)
        sys.exit(0)

    signal.signal(signal.SIGTERM, stop)
    while True:
        time.sleep(0.2)


def snapshot(args: list[str]) -> int:
    src, dst = Path(option(args, "--data-dir")), Path(option(args, "--to"))
    log("snapshot", src, to=str(dst))
    pid_file = src / "stack.pid"
    if pid_file.is_file() and alive(int(pid_file.read_text(encoding="utf-8") or "0")):
        sys.stderr.write("refused: a store holds the source folder\n")
        return 4
    if not (src / MARKER).is_file() or (dst.exists() and any(dst.iterdir())):
        sys.stderr.write("refused: no marker in the source, or the destination is not empty\n")
        return 4
    shutil.copytree(src, dst, dirs_exist_ok=True)
    (dst / "stack.pid").unlink(missing_ok=True)
    say({"event": "info", "snapshot": str(dst)})
    return 0


def chat_messages(chats: dict[str, dict[str, object]], conv: str) -> list[str]:
    value = chats[conv]["messages"]
    return [str(x) for x in value] if isinstance(value, list) else []


def seed(args: list[str]) -> int:
    folder = store_dir(option(args, "--store"))
    log("seed", folder)
    chats = load(folder)
    for line in Path(option(args, "--file")).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        chats.setdefault(row["id"], {"workspace": row.get("workspace"), "messages": []})
    save(folder, chats)
    say({"event": "info", "seeded": len(chats)})
    return 0


def spend(variable: str) -> bool:
    """The environment variable names a file holding a count: while it is above 0, use one up and return True."""
    path = os.environ.get(variable)
    if not path or not Path(path).is_file():
        return False
    left = int(Path(path).read_text(encoding="utf-8").strip() or "0")
    if left <= 0:
        return False
    Path(path).write_text(str(left - 1), encoding="utf-8")
    return True


def ingest(args: list[str]) -> int:
    folder, conv = store_dir(option(args, "--store")), option(args, "--conv")
    log("ingest", folder)
    if spend("FAKE_CLI_FAIL_INGEST"):
        sys.stderr.write(f"error: ingest failed in {folder} (home {Path.home()})\n")
        return 1
    chats = load(folder)
    chat = chats.setdefault(conv, {"workspace": option(args, "--workspace") or None, "messages": [], "cwd": f"file://{folder}/work"})  # like the real ingest: the feed-time path
    messages = chat["messages"]
    assert isinstance(messages, list)
    for line in Path(option(args, "--file")).read_text(encoding="utf-8").splitlines():
        messages.append(json.loads(line)["content"])
    save(folder, chats)
    say({"event": "run_end", "exit": "complete", "compactionFailed": 0})
    return 0


def ask(args: list[str]) -> int:
    folder, conv, question = store_dir(option(args, "--store")), option(args, "--conv"), option(args, "--question")
    chats = load(folder)
    asked_before = [m for c in chats for m in chat_messages(chats, c) if m.startswith("ASKED:")]
    log("ask", folder, asked_before=asked_before, cwd=str(chats.get(conv, {}).get("cwd")))
    chats.setdefault(conv, {"workspace": option(args, "--workspace") or None, "messages": []})
    if os.environ.get("FAKE_CLI_ASKED") == "1":  # an ask that writes into its store (the isolation test)
        written = chats[conv]["messages"]
        assert isinstance(written, list)
        written.append(f"ASKED:{question}:{folder}")
    save(folder, chats)
    dump_to = option(args, "--dump-requests")
    if dump_to:
        Path(dump_to).mkdir(parents=True, exist_ok=True)
        body = json.dumps({"messages": [{"role": "system", "content": f"Set working directory to {chats[conv].get('cwd')}"}, {"role": "user", "content": question}]}, sort_keys=True)
        Path(dump_to, "request-001.json").write_text(body, encoding="utf-8")
    say({"event": "run_start", "versions": {"cli": "fake"}})
    if dump_to:
        say({"event": "request", "sha256": hashlib.sha256(body.encode()).hexdigest()})
    if os.environ.get("FAKE_CLI_IGNORED") == "1":
        say({"event": "setting_ignored", "setting": "temperature", "value": 0, "why": "fake"})
    if "FAILME" in question and spend("FAKE_CLI_FAIL_FILE"):
        if os.environ.get("FAKE_CLI_NO_ANSWER_EXIT0") == "1":
            say({"event": "run_end", "exit": "error", "compactionFailed": 0})
            return 0
        sys.stderr.write(f"error: Compute error in {folder} (home {Path.home()})\n")
        say({"event": "run_end", "exit": "error", "compactionFailed": 0})
        return 1
    early = os.environ.get("FAKE_CLI_END_EARLY")
    if early and "ENDEARLY" in question:
        if os.environ.get("FAKE_CLI_EARLIER_RUN_END"):  # an earlier run_end in the same ask (the CLI prints one per run): the result must use the LAST one
            say({"event": "run_end", "exit": os.environ["FAKE_CLI_EARLIER_RUN_END"], "compactionFailed": 0})
        if os.environ.get("FAKE_CLI_END_EARLY_NO_TEXT") != "1":
            say({"event": "answer", "text": "I was still searching when I stopped", "promptN": 10, "predictedN": 2, "final": False})
        say({"event": "run_end", "exit": early, "compactionFailed": 0})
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
    handlers = {"stack": stack, "seed": seed, "ingest": ingest, "ask": ask, "snapshot": snapshot}
    return handlers[command](args)


if __name__ == "__main__":
    raise SystemExit(main())
