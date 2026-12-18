"""The model servers an arm needs: a summary model (compaction) and a chat model (the answerer), started through the ProcessManager.

`fake`: two `margin_bench.e2e.fake_llama` processes (tests). `real`: two llama-server processes with the plan's flags (section 2a), for the later pilot; the model
files are named in the owner's run.sh (`SUMMARY_MODEL`, `LEGACY_MODEL`) and found only by reading that config, never by starting the owner's server.
A real server is started on a free port that is never 8123, 8124, 6026 or 8888 (procs.refuse_live_argv).
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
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


@dataclass(frozen=True)
class Servers:
    summary_url: str
    chat_url: str
    window: int
    pids: tuple[int, ...]


def real_chat_argv(model: Path, port: int, window: int) -> list[str]:
    """The plan's chat-model flags (section 2a), minus the drafter, the vision file and the host cache, for determinism."""
    return [
        "llama-server", "-m", str(model), "--host", "127.0.0.1", "--port", str(port), "-c", str(window), "-np", "1", "-ngl", "99", "-fa", "on",
        "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "-b", "2048", "-ub", "2048", "--jinja", "--no-reasoning-preserve", "--cache-ram", "0",
        "--tools", "read_file,file_glob_search,grep_search", "--seed", str(SEED),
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


def _start(procs: ProcessManager, name: str, argv: list[str], port: int, timeout: float) -> Managed:
    child = procs.start(name, argv, cwd=HERE)
    wait_http(f"http://127.0.0.1:{port}/health", timeout, child.alive)
    return child


def start_servers(procs: ProcessManager, spec: ServerSpec, window: int, request_log_dir: Path) -> Servers:
    """Start the summary server and the chat server (context `window`); the caller stops them with the manager."""
    request_log_dir.mkdir(parents=True, exist_ok=True)
    summary_port, chat_port = pick_port(), pick_port()
    if spec.kind == "fake":
        if spec.script is None:
            raise ValueError("fake servers need a script file")
        a = _start(procs, f"fake-summary-{summary_port}", fake_argv(summary_port, 32768, spec.script, request_log_dir / "summary-requests.jsonl"), summary_port, 30)
        b = _start(procs, f"fake-chat-{chat_port}", fake_argv(chat_port, window, spec.script, request_log_dir / "chat-requests.jsonl"), chat_port, 30)
    elif spec.kind == "real":
        for model in (spec.qwen, spec.summary_model):
            if not model.is_file():
                raise FileNotFoundError(f"model file not found: {model}")
        a = _start(procs, f"summary-{summary_port}", real_summary_argv(spec.summary_model, summary_port, spec.summary_ngl), summary_port, 600)
        b = _start(procs, f"chat-{chat_port}", real_chat_argv(spec.qwen, chat_port, window), chat_port, 900)
    else:
        raise ValueError(f"server kind must be fake or real, got {spec.kind!r}")
    return Servers(f"http://127.0.0.1:{summary_port}", f"http://127.0.0.1:{chat_port}", window, (a.pid, b.pid))


def sha256_cached(path: Path, cache: Path) -> str:
    """sha256 of a (large) file, remembered in `cache` by (path, size, mtime) so a 33 GB model is read once."""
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
