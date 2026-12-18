"""One question, one mode, one window, one arm: throwaway store, feed, ask, result (docs/plans/longmemeval-adapter.md sections 2a, 2c, 2e, 4).

Steps (every child is started through the ProcessManager and stopped by PID in a `finally`):
  1. `margin-cli stack --summary-url <summary server> [--model <chat server>]`. The `--model` flag is the background-jobs switch: without it the store's
     model gate is never free, so page summaries, tree-node upgrades and the pin observer stay off (plan 2d). `--background-jobs on` passes it.
  2. Mode 1: `ingest` the one chat. Mode 2: `seed` the empty chats into one project, then `ingest` each session chat.
  3. `ask` in the question chat with `--no-cwd`, `--date <question date>`, temperature 0 and a fixed seed through `--settings`, requests dumped.
  4. The events become one Result.
`s5` switches on the margin-cli flags slice S5 adds (`ingest --workspace`): Mode 2 then skips the empty-chat seed. It is off until S5 lands.
"""

from __future__ import annotations

import contextlib
import json
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from margin_bench.retrieval.longmemeval import Question

from . import arms as armsmod
from . import evidence as evidencemod
from . import feed as feedmod
from .cli import TEMPERATURE_SEED, THRESHOLD, CliOutputError, CliRun, CliTimeout, Event, MarginCli
from .hybrid import Embedding, Hybrid
from .jsonx import get_int, get_str
from .procs import ProcessManager
from .redact import portable_argv
from .results import SCHEMA, Key, Result, ResultStore
from .servers import Servers

SETTINGS = {"temperature": 0, "customJson": json.dumps({"seed": TEMPERATURE_SEED})}


class FeedFailed(RuntimeError):
    """A seed or ingest command did not exit 0 or 5; the question is not asked and no result is written."""


class AskFailed(RuntimeError):
    """`ask` exited with a code other than 0 or 5, or printed no `answer` event: there is no answer to score (a failed ask must never become an empty 'no')."""

    def __init__(self, message: str, exit_code: int, stderr: str) -> None:
        super().__init__(message)
        self.exit_code, self.stderr = exit_code, stderr


ATTEMPTS = 2  # a failed question is retried once, in the same run


@dataclass(frozen=True)
class Context:
    cli: MarginCli
    procs: ProcessManager
    store: ResultStore
    work: Path
    run_id: str
    config_hash: str
    versions: dict[str, object]
    background_jobs: bool
    s5: bool = False
    repo: Path | None = None
    embedding: Embedding | None = None  # the hybrid arm's embedding model (started once per run)


def cli_commit(bin_path: Path) -> str:
    """The git commit of the checkout holding margin-cli ('unknown' when it is not a git checkout)."""
    for folder in bin_path.resolve().parents:
        if (folder / ".git").exists():
            done = subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
            return done.stdout.strip() or "unknown"
    return "unknown"


def _tool_calls(runs: list[CliRun]) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []
    results: dict[str, Event] = {}
    for run in runs:
        for event in run.of_kind("tool_result"):
            results[get_str(event, "id")] = event
    for run in runs:
        for event in run.of_kind("tool_call"):
            outcome = results.get(get_str(event, "id"), {})
            calls.append({"name": get_str(event, "name"), "args": get_str(event, "arguments"), "chars": get_int(outcome, "chars"),
                          "isError": outcome.get("isError") is True, "refused": outcome.get("refused") is True})
    return calls


def _compactions(phase: str, run: CliRun) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for event in run.of_kind("compaction"):
        out.append({"phase": phase, "kind": event.get("kind"), "tokensBefore": event.get("tokensBefore"), "tokensAfter": event.get("tokensAfter"),
                    "summaryChars": event.get("summaryChars"), "episode": event.get("episode")})
    return out


def _workspace_flag(ctx: Context, question: Question, built: feedmod.Feed) -> list[str]:
    """With `--s5` the session chats of Mode 2 live in the feed's project (`Feed.workspace`, made by `ingest --workspace`); the question chat must land in the same project, or
    `search_chats` (which looks only inside the asking chat's workspace) finds none of them."""
    return ["--workspace", built.workspace] if ctx.s5 and built.mode == 2 and built.workspace else []


def _feed(ctx: Context, question: Question, built: feedmod.Feed, store_url: str, window: int, folder: Path) -> list[CliRun]:
    runs: list[CliRun] = []

    def checked(run: CliRun) -> CliRun:
        runs.append(run)
        if run.exit_code not in (0, 5):
            raise FeedFailed(f"margin-cli {run.command} exited {run.exit_code}: {run.stderr.strip()[-400:]}")
        return run

    if built.seed_file and not (ctx.s5 and built.mode == 2):
        checked(ctx.cli.run("seed", ["--store", store_url, "--file", str(folder / built.seed_file)]))
    for chat, name in built.ingests:
        extra = _workspace_flag(ctx, question, built)
        checked(ctx.cli.run("ingest", ["--store", store_url, "--conv", chat, "--file", str(folder / name), "--window", str(window),
                                       "--threshold", str(THRESHOLD), *extra]))
    return runs


def _failure_text(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"[:600]


def guarded(ctx: Context, key: Key, attempt: Callable[[], Result]) -> Result | None:
    """Run `attempt` up to ATTEMPTS times. A success after a failure keeps the result and records the failed attempts in `retries`. A question that fails every time
    gets `failed/<same path>.json` (exit code, stderr tail, timestamp, one line per attempt) and NO result file; the run goes on with the next question."""
    failures: list[str] = []
    last: Exception | None = None
    for _ in range(ATTEMPTS):
        try:
            result = attempt()
        except (FeedFailed, AskFailed, CliTimeout, CliOutputError, RuntimeError, OSError, ValueError) as error:
            failures.append(_failure_text(error))
            last = error
            print(f"{key.qid} mode {key.mode} window {key.window} {key.arm}: attempt failed ({failures[-1][:120]})", flush=True)
            continue
        if failures:
            result.retries = failures
            ctx.store.write(key, result)
        return result
    code = last.exit_code if isinstance(last, AskFailed) else -1
    tail = last.stderr.strip()[-400:] if isinstance(last, AskFailed) else ""
    ctx.store.write_failed(key, {"qid": key.qid, "mode": key.mode, "window": key.window, "arm": key.arm, "run_id": ctx.run_id, "cli_exit_code": code, "stderr_tail": tail,
                                 "timestamp": datetime.now(UTC).isoformat(timespec="seconds"), "attempts": failures})
    return None


def run_question(ctx: Context, question: Question, mode: int, window: int, arm: str, servers: Servers) -> Result | None:
    """One question and arm, retried once on failure (`guarded`); None when it was dropped."""
    key = Key(question.id, mode, window, arm, ctx.background_jobs)
    return guarded(ctx, key, lambda: _attempt(ctx, question, mode, window, arm, servers))


def _attempt(ctx: Context, question: Question, mode: int, window: int, arm: str, servers: Servers) -> Result:
    key = Key(question.id, mode, window, arm, ctx.background_jobs)
    folder = ctx.work / "feeds" / f"mode{mode}" / question.id
    if arm not in armsmod.MEMORY_ARMS:  # floor and oracle feed other turns than the full haystack: a folder of their own per arm and window (hybrid feeds the margin haystack)
        folder = ctx.work / "feeds" / arm / f"mode{mode}" / f"w{window}" / question.id
    built = armsmod.feed_for(question, mode, window, arm)
    built.write(folder)
    (ctx.work / "bench-settings.json").write_text(json.dumps(SETTINGS), encoding="utf-8")
    scratch = ctx.work / "scratch" / f"bg-{'on' if ctx.background_jobs else 'off'}-m{mode}-{window}-{arm}-{question.id}"
    cwd = scratch / "cwd"
    cwd.mkdir(parents=True, exist_ok=True)
    cli = MarginCli(ctx.cli.bin, ctx.procs, ctx.cli.node, cwd, ctx.cli.env, ctx.cli.timeout)
    run_start = datetime.now(UTC).isoformat(timespec="seconds")
    stack = cli.start_stack(servers.summary_url, servers.chat_url if ctx.background_jobs else None, ctx.repo)
    retrieval: dict[str, object] = {"active": "fts5"}
    try:
        feed_runs = _feed(replace(ctx, cli=cli), question, built, stack.url, window, folder)
        dump = scratch / "requests"
        with contextlib.ExitStack() as hold:
            ask_url = stack.url
            embedding = ctx.embedding
            hybrid: Hybrid | None = None
            if arm == "hybrid":  # `ask` talks to the proxy; the feed went straight to the store (it ranks nothing)
                if embedding is None:
                    raise FeedFailed("the hybrid arm needs an embedding model (run.py starts one)")
                hybrid = hold.enter_context(Hybrid(stack.url, embedding.dense))
                hybrid.index_store()
                ask_url = hybrid.url
            asked = cli.run("ask", ["--store", ask_url, "--model", servers.chat_url, "--conv", built.question_chat, "--question", question.text,
                                    "--date", question.date, "--window", str(window), "--threshold", str(THRESHOLD), "--no-cwd",
                                    "--settings", str(ctx.work / "bench-settings.json"), "--dump-requests", str(dump), *armsmod.ask_flags(arm),
                                    *_workspace_flag(ctx, question, built)])
            if hybrid is not None and embedding is not None:
                retrieval = {"active": "hybrid", "embedding_model": embedding.model, "embedding_sha256": embedding.sha256, "fusion": "RRF k=60, first 50 of each", **hybrid.report()}
    finally:
        cli.stop_stack(stack)
    answers = asked.of_kind("answer")
    if asked.exit_code not in (0, 5) or not answers:
        raise AskFailed(f"margin-cli ask exited {asked.exit_code}" + ("" if answers else " with no answer event"), asked.exit_code, asked.stderr)
    ends = asked.of_kind("run_end")
    answer_event = answers[-1] if answers else {}
    end = ends[-1] if ends else {}
    compactions = [c for run in feed_runs for c in _compactions("feed", run)] + _compactions("ask", asked)
    failed = sum(get_int(e, "compactionFailed") for run in [*feed_runs, asked] for e in run.of_kind("run_end"))
    seen = evidencemod.measure(question, dump)
    start_event = asked.run_start() or {}
    versions = {**ctx.versions, "cli_run_start": start_event.get("versions"), "background_jobs": ctx.background_jobs}
    if arm in armsmod.MEMORY_ARMS:
        versions["retrieval"] = retrieval
    result = Result(
        schema=SCHEMA, run_id=ctx.run_id, config_hash=ctx.config_hash, run_start=run_start, qid=question.id, qtype=question.type,
        abstention=question.abstention, mode=mode, window=window, arm=arm, repeat=key.repeat, background_jobs=ctx.background_jobs,
        answer=get_str(answer_event, "text"), exit=get_str(end, "exit", "no_run_end"), cli_exit_code=asked.exit_code,
        tool_calls=_tool_calls([asked]), compactions=compactions, compaction_failed=failed, feed_events=sum(len(r.events) for r in feed_runs),
        settings_ignored=[{k: v for k, v in e.items() if k != "event"} for run in [*feed_runs, asked] for e in run.of_kind("setting_ignored")], padded_turns=list(built.padded), feed_names=dict(built.names), prompt_n=get_int(answer_event, "promptN"), predicted_n=get_int(answer_event, "predictedN"),
        request_hashes=[get_str(e, "sha256") for e in asked.of_kind("request")],
        commands=[portable_argv(argv, ctx.work, ctx.repo) for argv in [stack.argv, *(r.argv for r in [*feed_runs, asked])]],
        ms={"feed": sum(r.ms for r in feed_runs), "ask": asked.ms}, versions=versions, notes=armsmod.notes_for(question, window, arm),
        evidence_live_at_question=seen.live, evidence_tool=seen.tool,
    )
    ctx.store.write(key, result)
    return result

