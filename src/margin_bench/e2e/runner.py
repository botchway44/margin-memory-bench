"""What the two phases share: the run context, the failure types, the retry-once rule, and the readers of a margin-cli run's events (docs/plans/longmemeval-adapter.md 2a, 2c, 2e, 4).

The work is split in two phases (feedphase.py, askphase.py): the FEED phase builds one throwaway store per (question, mode, window, feed group) with only the summary model
running; the ASK phase copies that store (`margin-cli snapshot`) for each arm and asks with the chat model. `s5` switches on the margin-cli flags slice S5 added
(`ingest --workspace`): Mode 2 then skips the empty-chat seed.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from . import feed as feedmod
from .cli import TEMPERATURE_SEED, CliOutputError, CliRun, CliTimeout, Event, MarginCli
from .hybrid import Embedding
from .jsonx import get_int, get_str
from .procs import ProcessManager
from .redact import portable
from .results import Key, Result, ResultStore

SETTINGS = {"temperature": 0, "customJson": json.dumps({"seed": TEMPERATURE_SEED})}


class FeedFailed(RuntimeError):
    """A seed or ingest command did not exit 0 or 5; the question is not asked and no result is written."""


class AskFailed(RuntimeError):
    """`ask` exited with a code other than 0 or 5, or printed no `answer` event, and its run_end is not turn_limit, loop or stalled: there is no answer to score, so an infrastructure failure is never turned into an empty 'no'.
    A run that ended early (turn_limit, loop, stalled) is NOT this error: it is a recorded model outcome, flagged `ended_early` in its result file."""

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
    paper_max_tokens: int | None = None  # `--paper-max-tokens`: the answer limit of the paper-style arms (default: the lane's own limit, 4096 for LongMemEval)
    drain_timeout: float = 3600.0  # features-on feed: seconds to wait for the store's background jobs to finish before the stack is stopped


def cli_commit(bin_path: Path) -> str:
    """The git commit of the checkout holding margin-cli ('unknown' when it is not a git checkout)."""
    for folder in bin_path.resolve().parents:
        if (folder / ".git").exists():
            done = subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
            return done.stdout.strip() or "unknown"
    return "unknown"


def tool_calls_of(runs: list[CliRun]) -> list[dict[str, object]]:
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


def compactions_of(phase: str, run: CliRun) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for event in run.of_kind("compaction"):
        out.append({"phase": phase, "kind": event.get("kind"), "tokensBefore": event.get("tokensBefore"), "tokensAfter": event.get("tokensAfter"),
                    "summaryChars": event.get("summaryChars"), "episode": event.get("episode")})
    return out


def workspace_flag(ctx: Context, built: feedmod.Feed) -> list[str]:
    """With `--s5` the session chats of Mode 2 live in the feed's project (`Feed.workspace`, made by `ingest --workspace`); the question chat must land in the same project, or
    `search_chats` (which looks only inside the asking chat's workspace) finds none of them."""
    return ["--workspace", built.workspace] if ctx.s5 and built.mode == 2 and built.workspace else []


def failure_text(error: Exception, ctx: Context | None = None) -> str:
    """One line for a file or the console. With `ctx` the work folder, the Margin checkout and the home folder become `$WORK`, `$MARGIN_REPO` and `~` (the real CLI's stderr holds absolute paths)."""
    text = f"{type(error).__name__}: {error}"
    return (portable(text, ctx.work, ctx.repo) if ctx else text)[:600]


def guarded(ctx: Context, key: Key, attempt: Callable[[], Result]) -> Result | None:
    """Run `attempt` up to ATTEMPTS times. A success after a failure keeps the result and records the failed attempts in `retries`. A question that fails every time
    gets `failed/<same path>.json` (exit code, stderr tail, timestamp, one line per attempt) and NO result file; the run goes on with the next question."""
    failures: list[str] = []
    last: Exception | None = None
    for _ in range(ATTEMPTS):
        try:
            result = attempt()
        except (FeedFailed, AskFailed, CliTimeout, CliOutputError, RuntimeError, OSError, ValueError) as error:
            failures.append(failure_text(error, ctx))
            last = error
            print(f"{key.qid} mode {key.mode} window {key.window} {key.arm}: attempt failed ({failures[-1][:120]})", flush=True)
            continue
        if failures:
            result.retries = [*result.retries, *failures]
            ctx.store.write(key, result)
        return result
    code = last.exit_code if isinstance(last, AskFailed) else -1
    tail = portable(last.stderr.strip()[-400:], ctx.work, ctx.repo) if isinstance(last, AskFailed) else ""
    ctx.store.write_failed(key, {"qid": key.qid, "mode": key.mode, "window": key.window, "arm": key.arm, "run_id": ctx.run_id, "cli_exit_code": code, "stderr_tail": tail,
                                 "timestamp": datetime.now(UTC).isoformat(timespec="seconds"), "attempts": failures})
    return None


