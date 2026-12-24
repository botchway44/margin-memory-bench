"""The model servers an arm needs: a summary model (compaction) and a chat model (the answerer), started through the ProcessManager.

`fake`: two `margin_bench.e2e.fake_llama` processes (tests). `real`: two llama-server processes with the plan's flags (section 2a), for the later pilot; the model
files are named in the owner's run.sh (`SUMMARY_MODEL`, `LEGACY_MODEL`) and found only by reading that config, never by starting the owner's server.
A real server is started on a free port that is never 8123, 8124, 6026 or 8888 (procs.refuse_live_argv).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .procs import Managed, ProcessManager, pick_port, wait_http

SEED = 20261217
HOME_MODELS = Path.home() / ".lmstudio" / "models"
DEFAULT_QWEN = HOME_MODELS / "ggml-org" / "Qwen4-35B-A3B-GGUF" / "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
DEFAULT_SUMMARY = HOME_MODELS / "unsloth" / "gemma-4-E4B-it-GGUF" / "gemma-4-E4B-it-Q3_K_S.gguf"
HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ServerSpec:
    kind: str  # "fake" | "real"
    script: Path | None = None  # fake only
    qwen: Path = DEFAULT_QWEN
    summary_model: Path = DEFAULT_SUMMARY
    summary_ngl: int = 99
    chat_tools: tuple[str, ...] = ()  # the llama-server tools of the chat model (asktools.DEFAULT unless --chat-tools says otherwise)


@dataclass(frozen=True)
class Servers:
    summary_url: str
    chat_url: str
    window: int
    pids: tuple[int, ...]


def real_chat_argv(model: Path, port: int, window: int, tools: Sequence[str] = ("read_file", "file_glob_search", "grep_search")) -> list[str]:
    """The plan's chat-model flags (section 2a), minus the drafter, the vision file and the host cache, for determinism."""
    return [
        "llama-server", "-m", str(model), "--host", "127.0.0.1", "--port", str(port), "-c", str(window), "-np", "1", "-ngl", "99", "-fa", "on",
        "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "-b", "2048", "-ub", "2048", "--jinja", "--no-reasoning-preserve", "--cache-ram", "0",
        *(["--tools", ",".join(tools)] if tools else []), "--seed", str(SEED),
    ]


def real_summary_argv(model: Path, port: int, ngl: int = 99) -> list[str]:
    """The summary model's flags; `ngl` 0 runs it on the CPU (the ask phase, where it must not share the GPU with the chat model)."""
    return [
        "llama-server", "-m", str(model), "--host", "127.0.0.1", "--port", str(port), "-c", "32768", "-np", "1", "-ngl", str(ngl), "-fa", "on", "--jinja",
        "--cache-ram", "0", "--temp", "0", "--seed", str(SEED),
    ]


_SHARD = re.compile(r"^(.*)-(\d{5})-of-(\d{5})(\.gguf)$")


def model_files(first: Path) -> list[Path]:
    """Every file of a model: a sharded `X-00001-of-00003.gguf` gives all three shards, anything else gives itself."""
    found = _SHARD.match(first.name)
    if not found:
        return [first]
    stem, _, count, suffix = found.groups()
    return [first.with_name(f"{stem}-{n:05d}-of-{count}{suffix}") for n in range(1, int(count) + 1)]


def fake_argv(port: int, window: int, script: Path, log: Path) -> list[str]:
    return [sys.executable, "-m", "margin_bench.e2e.fake_llama", "--port", str(port), "--ctx", str(window), "--script", str(script), "--log", str(log)]


def scratch_cwd(log_dir: Path) -> Path:
    """An EMPTY folder (next to the server logs) for a real model server to run in: the chat server's file tools resolve relative paths from its working folder, so it must never be this package."""
    folder = log_dir / "server-cwd"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _start(procs: ProcessManager, name: str, argv: list[str], port: int, timeout: float, cwd: Path = HERE) -> Managed:
    child = procs.start(name, argv, cwd=cwd)
    wait_http(f"http://127.0.0.1:{port}/health", timeout, child.alive)
    return child


@dataclass(frozen=True)
class Server:
    """One started model server: its URL and the PID the process manager stops it by."""

    url: str
    pid: int
    managed: Managed


def start_summary_server(procs: ProcessManager, spec: ServerSpec, ngl: int, log_dir: Path) -> Server:
    """The summary model (gemma) alone. `ngl` 99 puts it on the GPU (the feed phase), 0 on the CPU (the ask phase, beside the chat model)."""
    log_dir.mkdir(parents=True, exist_ok=True)
    port = pick_port()
    if spec.kind == "fake":
        if spec.script is None:
            raise ValueError("fake servers need a script file")
        child = _start(procs, f"fake-summary-{port}", fake_argv(port, 32768, spec.script, log_dir / "summary-requests.jsonl"), port, 30)
    elif spec.kind == "real":
        if not spec.summary_model.is_file():
            raise FileNotFoundError(f"model file not found: {spec.summary_model}")
        child = _start(procs, f"summary-{port}", real_summary_argv(spec.summary_model, port, ngl), port, 600, scratch_cwd(log_dir))
    else:
        raise ValueError(f"server kind must be fake or real, got {spec.kind!r}")
    return Server(f"http://127.0.0.1:{port}", child.pid, child)


def start_chat_server(procs: ProcessManager, spec: ServerSpec, window: int, log_dir: Path) -> Server:
    """The chat model (Qwen4) alone, context `window`."""
    log_dir.mkdir(parents=True, exist_ok=True)
    port = pick_port()
    if spec.kind == "fake":
        if spec.script is None:
            raise ValueError("fake servers need a script file")
        child = _start(procs, f"fake-chat-{port}", fake_argv(port, window, spec.script, log_dir / "chat-requests.jsonl"), port, 30)
    elif spec.kind == "real":
        if not spec.qwen.is_file():
            raise FileNotFoundError(f"model file not found: {spec.qwen}")
        child = _start(procs, f"chat-{port}", real_chat_argv(spec.qwen, port, window, spec.chat_tools), port, 900, scratch_cwd(log_dir))
    else:
        raise ValueError(f"server kind must be fake or real, got {spec.kind!r}")
    return Server(f"http://127.0.0.1:{port}", child.pid, child)


def start_servers(procs: ProcessManager, spec: ServerSpec, window: int, request_log_dir: Path) -> Servers:
    """Both servers, summary first (used by the paper arm's test; the run itself starts them phase by phase)."""
    summary = start_summary_server(procs, spec, spec.summary_ngl, request_log_dir)
    chat = start_chat_server(procs, spec, window, request_log_dir)
    return Servers(summary.url, chat.url, window, (summary.pid, chat.pid))


def default_hash_cache() -> Path:
    """`~/.cache/margin-bench/hashes.json` (`$MARGIN_BENCH_CACHE_DIR` replaces the folder): one cache for every run, outside every work folder, so no published folder holds a path from it."""
    folder = Path(os.environ["MARGIN_BENCH_CACHE_DIR"]) if os.environ.get("MARGIN_BENCH_CACHE_DIR") else Path.home() / ".cache" / "margin-bench"
    return folder / "hashes.json"


def sha256_cached(path: Path, cache: Path) -> str:
    """sha256 of a (large) file, remembered in `cache` (default_hash_cache) by (path, size, mtime) so a 33 GB model is read once, in any run."""
    stat = path.stat()
    key = f"{path}|{stat.st_size}|{stat.st_mtime_ns}"
    known: dict[str, str] = {}
    if cache.is_file():
        loaded: object = json.loads(cache.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            known = {str(k): str(v) for k, v in loaded.items()}
    if key in known:
        return known[key]
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    known[key] = digest.hexdigest()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(known, indent=1), encoding="utf-8")
    return known[key]
