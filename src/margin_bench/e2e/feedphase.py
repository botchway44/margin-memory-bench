"""The FEED phase: one fed store per (question, mode, window, feed group), built with only the summary model running (owner, 2026-12-18: feed with gemma, then ask with Qwen4).

A feed group is what shares a feed: `memory` is the margin AND hybrid arms (the same fed store, so a difference in summary wording cannot leak into the retrieval comparison);
`floor` and `oracle` feed different content and keep their own. Each job runs `margin-cli stack --data-dir <work>/stores/<id> --keep`, the seed and ingest commands, and then stops
the store. The folder is named by the neutral tag (feed.neutral_tag) because the store writes its own path into the chat text the model reads. A finished feed leaves
`<work>/stores/<id>.fed.json` (the commands, compactions, timings, and the hash of the fed folder); a run that finds it does not feed again, so a crash between the phases resumes at the ask phase.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from margin_bench.retrieval.longmemeval import Question

from . import arms as armsmod
from . import feed as feedmod
from . import idle_chat
from .cli import THRESHOLD, CliOutputError, CliRun, CliTimeout, MarginCli
from .drain import drain
from .jsonx import as_dict, get_int
from .product import search_env
from .redact import portable_argv
from .results import atomic_write
from .runner import ATTEMPTS, Context, FeedFailed, compactions_of, failure_text, workspace_flag
from .storehash import dir_sha256


@dataclass(frozen=True)
class IdleChatStub:
    """The idle chat-model stand-in of a features-on feed: its URL and the log of the requests it refused."""

    url: str
    log: Path


GROUP_ARM = {"memory": "margin", "floor": "floor", "oracle": "oracle"}  # the arm whose feed the group uses (margin and hybrid feed the same)


def group_of(arm: str) -> str | None:
    """The feed group of an arm; None for paper-oracle, which feeds nothing."""
    if arm in armsmod.MEMORY_ARMS:
        return "memory"
    return arm if arm in ("floor", "oracle") else None


@dataclass(frozen=True)
class FeedJob:
    question: Question
    mode: int
    window: int
    group: str

    @property
    def built(self) -> feedmod.Feed:
        return armsmod.feed_for(self.question, self.mode, self.window, GROUP_ARM[self.group])

    @property
    def ident(self) -> str:
        return f"{self.built.names['tag']}-m{self.mode}-w{self.window}"


def store_path(work: Path, job: FeedJob) -> Path:
    return work / "stores" / job.ident


def marker_path(work: Path, job: FeedJob) -> Path:
    return work / "stores" / f"{job.ident}.fed.json"


def read_fed(work: Path, job: FeedJob) -> dict[str, object] | None:
    path = marker_path(work, job)
    return as_dict(json.loads(path.read_text(encoding="utf-8")), str(path)) if path.is_file() else None


def _ingest_all(ctx: Context, cli: MarginCli, built: feedmod.Feed, store_url: str, window: int, folder: Path) -> list[CliRun]:
    runs: list[CliRun] = []

    def checked(run: CliRun) -> None:
        runs.append(run)
        if run.exit_code not in (0, 5):
            raise FeedFailed(f"margin-cli {run.command} exited {run.exit_code}: {run.stderr.strip()[-400:]}")

    if built.seed_file and not (ctx.s5 and built.mode == 2):
        checked(cli.run("seed", ["--store", store_url, "--file", str(folder / built.seed_file)]))
    for chat, name in built.ingests:
        checked(cli.run("ingest", ["--store", store_url, "--conv", chat, "--file", str(folder / name), "--window", str(window), "--threshold", str(THRESHOLD),
                                   *workspace_flag(ctx, built)]))
    return runs


def _attempt(ctx: Context, job: FeedJob, summary_url: str, idle: IdleChatStub | None = None) -> dict[str, object]:
    built = job.built
    folder = ctx.work / "feeds" / job.ident
    built.write(folder)
    target = store_path(ctx.work, job)
    shutil.rmtree(target, ignore_errors=True)  # a half-fed folder from a failed attempt or a killed run is ours: start over
    cwd = ctx.work / "scratch" / f"feed-{job.ident}"
    cwd.mkdir(parents=True, exist_ok=True)
    cli = MarginCli(ctx.cli.bin, ctx.procs, ctx.cli.node, cwd, {**ctx.cli.env, **search_env("margin")}, ctx.cli.timeout)  # the feed is words only, whichever arm asks it later
    stack = cli.start_stack(summary_url, idle.url if idle else None, ctx.repo, extra=["--data-dir", str(target), "--keep"], background_jobs=ctx.background_jobs)
    drained: dict[str, object] = {}
    asked_before = idle_chat.requests(idle.log) if idle else 0
    try:
        runs = _ingest_all(ctx, cli, built, stack.url, job.window, folder)
        if ctx.background_jobs:  # the jobs must finish before the store stops (the tree upgrade is a daemon thread); a timeout is recorded, never a silent pass
            done = drain(stack.url, [chat for chat, _ in built.ingests], ctx.drain_timeout)
            drained = {"drain": "ok" if done.ok else ("drain_timeout" if done.left else "drain_stuck"), "drain_s": round(done.seconds, 1), "drain_summarize_calls": done.summarize_calls,
                       "drain_left": done.left, "drain_stuck": done.stuck}
            if done.left:
                ctx.store.update_run(["notes", "drain_timeout", job.ident], done.left)
            if done.stuck:
                ctx.store.update_run(["notes", "drain_stuck", job.ident], done.stuck)
    finally:
        cli.stop_stack(stack)
    if idle and (asked := idle_chat.requests(idle.log) - asked_before) > 0:  # the stand-in must never be asked to write: that is a finding, so the feed FAILS
        ctx.store.update_run(["notes", "chat_model_requests", job.ident], asked)
        print(f"{job.question.id}: CHAT MODEL WAS ASKED TO WRITE {asked} time(s) during the features-on feed of {job.ident} (see {idle.log.name}); the feed is failed", flush=True)
        raise FeedFailed(f"the chat model was asked to write {asked} time(s) during a features-on feed (the idle stand-in refused them)")
    ignored = [{k: v for k, v in e.items() if k != "event"} for run in runs for e in run.of_kind("setting_ignored")]
    failed = sum(get_int(e, "compactionFailed") for run in runs for e in run.of_kind("run_end"))
    return {"ident": job.ident, "qid": job.question.id, "mode": job.mode, "window": job.window, "group": job.group, "run_id": ctx.run_id,
            "commands": [portable_argv(argv, ctx.work, ctx.repo) for argv in [stack.argv, *(r.argv for r in runs)]],
            "feed_events": sum(len(r.events) for r in runs), "compactions": [c for r in runs for c in compactions_of("feed", r)], "compaction_failed": failed,
            "ms_feed": sum(r.ms for r in runs), "padded": list(built.padded), "names": dict(built.names), "settings_ignored": ignored,
            "fed_store_sha256": dir_sha256(target), **drained,
            **({"background_jobs": True, "chat_model_requests": idle_chat.requests(idle.log) - asked_before} if idle else {})}  # features-on: how many times the idle stand-in was asked to write (must be 0)


def feed_job(ctx: Context, job: FeedJob, summary_url: str, idle: IdleChatStub | None = None) -> tuple[bool, str]:
    """Feed one job, retried once. Returns (fed, why): the marker is written on success, and `why` is the last failure when it did not work."""
    failures: list[str] = []
    for _ in range(ATTEMPTS):
        try:
            marker = _attempt(ctx, job, summary_url, idle)
        except (FeedFailed, CliTimeout, CliOutputError, RuntimeError, OSError, ValueError) as error:
            failures.append(f"feed: {failure_text(error, ctx)}")
            print(f"{job.question.id} mode {job.mode} window {job.window} feed {job.group}: attempt failed ({failures[-1][:120]})", flush=True)
            continue
        marker["retries"] = failures
        atomic_write(marker_path(ctx.work, job), json.dumps(marker, indent=1, ensure_ascii=False) + "\n")
        return True, ""
    return False, "; ".join(failures)
