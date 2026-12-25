"""The two phases of a run, one window at a time (owner, 2026-12-18: "feed with gemma, then ask with Qwen4").

FEED   only the summary model runs (on the GPU, `--summary-ngl`); every store the window needs is fed once and kept (feedphase.py); then the summary server is stopped.
ASK    the chat model runs, with the summary model on the CPU (`-ngl 0`) for the rare compaction at question time; every arm asks a copy of its fed store (askphase.py).
The two are never loaded together on the GPU. Each phase starts with the memory pre-flight for ITS model set. A question that fails every attempt in either phase is dropped from every arm of its (window, mode) cell, and only that cell: it is still tried at the other windows and modes.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

from margin_bench.retrieval.longmemeval import Question

from . import memcheck, paper
from . import servers as serversmod
from .askphase import ask_arm
from .feedphase import FeedJob, IdleChatStub, feed_job, group_of, read_fed
from .procs import Managed, pick_port, wait_http
from .results import Key, Result
from .runner import ATTEMPTS, Context, guarded
from .sampler import Sampler
from .servers import Servers, ServerSpec

Item = tuple[Question, int, int, str]  # (question, mode, window, arm)
ASK_SUMMARY_NGL = 0  # beside the chat model the summary model runs on the CPU


@dataclass(frozen=True)
class MemorySettings:
    margin_bytes: int = int(memcheck.DEFAULT_MARGIN_GB * memcheck.GB)
    swap_percent: int = memcheck.DEFAULT_SWAP_PERCENT
    skip: bool = False
    skip_swap: bool = False
    max_swap_used_bytes: int = int(memcheck.DEFAULT_MAX_SWAP_USED_GB * memcheck.GB)
    min_free_disk_bytes: int = 0


@dataclass
class RunState:
    dropped: set[tuple[str, int, int]] = field(default_factory=set)  # (question id, mode, window) cells where the question failed twice: dropped from every arm of THAT cell only
    dropped_arms: set[tuple[str, int, int, str]] = field(default_factory=set)  # a single-call arm has no feed and shares nothing with the Margin arms: when it fails twice only that arm is dropped
    waiting: int = 0  # runs the ask phase could not start because their feed is missing


def phase_models(spec: ServerSpec, phase: str) -> list[Path]:
    """The model files a phase loads: the summary model alone (feed), or the chat model and the summary model (ask)."""
    return [spec.summary_model] if phase == "feed" else [spec.qwen, spec.summary_model]


def gpu_models(spec: ServerSpec, phase: str) -> list[Path]:
    """The model files a phase loads ON THE GPU: the summary model in the feed phase (unless `--summary-ngl 0`), the chat model in the ask phase (the summary model there runs on the CPU)."""
    if phase == "feed":
        return [spec.summary_model] if spec.summary_ngl > 0 else []
    return [spec.qwen, *([spec.summary_model] if ASK_SUMMARY_NGL > 0 else [])]


def check_memory(spec: ServerSpec, phase: str, mem: MemorySettings, window: int, work: Path) -> None:
    if spec.kind != "real":
        return
    try:
        memcheck.preflight(phase_models(spec, phase), margin_bytes=mem.margin_bytes, swap_percent=mem.swap_percent, skip=mem.skip, skip_swap=mem.skip_swap,
                           max_swap_used_bytes=mem.max_swap_used_bytes, gpu_models=gpu_models(spec, phase), window=window, work=work, min_free_disk_bytes=mem.min_free_disk_bytes)
    except memcheck.MemoryRefused as error:
        raise SystemExit(f"memory pre-flight refused before the {phase} phase: {error}") from error


def is_dropped(state: RunState, question: Question, mode: int, window: int, arm: str) -> bool:
    if paper.drops_alone(question, arm):
        return (question.id, mode, window, arm) in state.dropped_arms
    return (question.id, mode, window) in state.dropped


def job_of(question: Question, mode: int, window: int, arm: str) -> FeedJob | None:
    group = group_of(arm)
    return FeedJob(question, mode, window, group) if group else None


def start_idle_chat(ctx: Context, log_dir: Path) -> tuple[IdleChatStub, Managed]:
    """The features-on feed's idle chat-model stand-in (idle_chat.py): `/slots` says idle, any request to write is refused and logged in `log_dir/idle-chat-requests.jsonl`."""
    log_dir.mkdir(parents=True, exist_ok=True)
    port = pick_port()
    log = log_dir / "idle-chat-requests.jsonl"
    child = ctx.procs.start(f"idle-chat-{port}", [sys.executable, "-m", "margin_bench.e2e.idle_chat", "--port", str(port), "--log", str(log)], cwd=Path(__file__).resolve().parent)
    wait_http(f"http://127.0.0.1:{port}/health", 30, child.alive)
    return IdleChatStub(f"http://127.0.0.1:{port}", log), child


def run_feed_phase(ctx: Context, spec: ServerSpec, window: int, todo: list[Item], state: RunState, mem: MemorySettings, log_dir: Path) -> None:
    """Feed every store the window's unfinished runs need and that is not fed yet; a feed that fails twice drops its question from every arm."""
    jobs: dict[str, tuple[FeedJob, list[tuple[Question, str]]]] = {}  # feed ident -> (the job, every (question, arm) that needs it): questions with one feed_id share one job
    for question, mode, w, arm in todo:
        job = job_of(question, mode, w, arm)
        if w == window and job is not None and (question.id, mode, w) not in state.dropped and read_fed(ctx.work, job) is None:
            jobs.setdefault(job.ident, (job, []))[1].append((question, arm))
    if not jobs:
        return
    check_memory(spec, "feed", mem, window, ctx.work)
    summary = serversmod.start_summary_server(ctx.procs, spec, spec.summary_ngl, log_dir)
    idle, idle_proc = start_idle_chat(ctx, log_dir) if ctx.background_jobs else (None, None)
    try:
        for job, users in jobs.values():
            if all((q.id, job.mode, window) in state.dropped for q, _ in users):
                continue
            fed, why = feed_job(ctx, job, summary.url, idle)
            print(f"{job.question.id} mode {job.mode} window {window} feed {job.group}: {'fed' if fed else 'FAILED'}", flush=True)
            if not fed:
                for q, arm in users:  # a failed shared feed drops EVERY question that was to be asked on it
                    state.dropped.add((q.id, job.mode, window))
                    ctx.store.write_failed(Key(q.id, job.mode, window, arm, ctx.background_jobs),
                                           {"qid": q.id, "mode": job.mode, "window": window, "arm": arm, "stage": "feed", "run_id": ctx.run_id, "cli_exit_code": -1,
                                            "stderr_tail": "", "timestamp": _now(), "attempts": why.split("; ")})
    finally:
        if idle_proc is not None:
            ctx.procs.stop(idle_proc)
        ctx.procs.stop(summary.managed)


def _now() -> str:
    from datetime import UTC, datetime

    return datetime.now(UTC).isoformat(timespec="seconds")


def run_ask_phase(ctx: Context, spec: ServerSpec, window: int, todo: list[Item], state: RunState, mem: MemorySettings, sampler: Sampler, log_dir: Path) -> None:
    """Ask every unfinished run of the window whose store is fed (and paper-oracle, which needs no store), one copy of the fed store per arm."""
    runnable: list[tuple[Item, FeedJob | None, dict[str, object] | None]] = []
    for item in todo:
        question, mode, w, arm = item
        if w != window or is_dropped(state, question, mode, w, arm):
            continue
        job = job_of(question, mode, w, arm)
        fed = read_fed(ctx.work, job) if job else None
        if job is not None and fed is None:
            state.waiting += 1
            continue
        runnable.append((item, job, fed))
    if not runnable:
        return
    check_memory(spec, "ask", mem, window, ctx.work)
    summary = serversmod.start_summary_server(ctx.procs, spec, ASK_SUMMARY_NGL, log_dir)
    chat = None
    try:
        chat = serversmod.start_chat_server(ctx.procs, spec, window, log_dir)
        servers = Servers(summary.url, chat.url, window, (summary.pid, chat.pid))
        sampler.window_start(window, chat.pid)
        for over in paper.exact_too_long(chat.url, [(q, arm) for (q, _m, _w, arm), _j, _f in runnable if paper.is_single_call(arm) and paper.drops_alone(q, arm)], window, ctx.paper_max_tokens):
            ctx.store.write_failed(Key(over.qid, 1, window, over.arm, ctx.background_jobs), over.record(ctx.run_id))  # truly over the window by the server's own count: that arm of that question only
            state.dropped_arms.add((over.qid, 1, window, over.arm))
            print(f"{over.qid} mode 1 window {window} {over.arm}: DROPPED, the prompt is {over.tokens} tokens by the server's count (prompt_too_long), this arm only (see failed/)", flush=True)
        for (question, mode, _w, arm), job, fed in runnable:
            if is_dropped(state, question, mode, window, arm):
                continue
            key = Key(question.id, mode, window, arm, ctx.background_jobs)
            result = _ask_one(ctx, key, question, arm, servers, job, fed)
            sampler.after_question(window, chat.pid)
            if result is None:
                if paper.drops_alone(question, arm):
                    state.dropped_arms.add((question.id, mode, window, arm))
                    print(f"{question.id} mode {mode} window {window} {arm}: DROPPED after {ATTEMPTS} failed attempts, this arm only (see failed/)", flush=True)
                    continue
                state.dropped.add((question.id, mode, window))
                print(f"{question.id} mode {mode} window {window} {arm}: DROPPED after {ATTEMPTS} failed attempts, from every arm of this window and mode (see failed/)", flush=True)
                continue
            print(f"{question.id} mode {mode} window {window} {arm}: exit {result.exit}, {len(result.compactions)} compaction(s), answer {result.answer[:60]!r}", flush=True)
    finally:
        if chat is not None:
            ctx.procs.stop(chat.managed)
        ctx.procs.stop(summary.managed)


def _ask_one(ctx: Context, key: Key, question: Question, arm: str, servers: Servers, job: FeedJob | None, fed: dict[str, object] | None) -> Result | None:
    if paper.is_single_call(arm) or job is None or fed is None:
        return guarded(ctx, key, lambda: paper.run_question(ctx, question, key.window, servers, arm))
    return guarded(ctx, key, lambda: ask_arm(ctx, job, fed, arm, servers))
