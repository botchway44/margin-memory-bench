"""The ASK phase: one question, one arm, asked against a COPY of the fed store (`margin-cli snapshot`), with the chat model running (docs/plans/longmemeval-adapter.md 2a, 2c, 4).

For each arm the fed folder is copied (the copy is hashed, so two arms of one feed are shown to read byte-identical stores), a `stack --data-dir <copy>` is started, `ask` runs in
the question chat with `--no-cwd`, `--date <question date>`, temperature 0 and a fixed seed through `--settings`, requests dumped, and the events become one Result. The copy is removed
afterwards; the fed folder is never touched. Every child is started through the ProcessManager and stopped by PID in a `finally`. The hybrid arm's `ask` talks to a proxy in front of
the copy (hybrid.py); the other arms talk to the store directly.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

from margin_bench.retrieval.longmemeval import Question

from . import arms as armsmod
from . import buildinfo, paths
from . import evidence as evidencemod
from .cli import TEMPERATURE_SEED, THRESHOLD, CliRun, MarginCli
from .feedphase import FeedJob
from .hybrid import Hybrid
from .jsonx import ShapeError, get_int, get_str
from .product import ARM as PRODUCT_ARM
from .product import retrieval_record, search_env, store_extra, wait_indexed
from .redact import portable, portable_argv
from .results import SCHEMA, Key, Result
from .runner import AskFailed, Context, FeedFailed, compactions_of, tool_calls_of, workspace_flag
from .servers import Servers
from .storehash import content_sha256

SETTINGS = {"temperature": 0, "customJson": json.dumps({"seed": TEMPERATURE_SEED})}


def _snapshot(ctx: Context, cli: MarginCli, source: Path, copy: Path) -> CliRun:
    shutil.rmtree(copy, ignore_errors=True)
    copy.parent.mkdir(parents=True, exist_ok=True)
    run = cli.run("snapshot", ["--data-dir", str(source), "--to", str(copy)])
    if run.exit_code != 0:
        raise FeedFailed(f"margin-cli snapshot exited {run.exit_code}: {run.stderr.strip()[-400:]}")
    return run


_NOTED: set[tuple[str, str]] = set()  # (work folder, arm) pairs whose request fields are already in run.json: once per process is enough


def note_request_fields(ctx: Context, arm: str, dump: Path) -> None:
    """The effective thinking, reasoning and sampling fields the server was sent, read from the arm's first dumped request, into run.json's notes (not the hash: a request exists only after the run began)."""
    token = (str(ctx.work), arm)
    first = buildinfo.first_request(dump)
    if token in _NOTED or first is None:
        return
    try:
        ctx.store.update_run(["notes", "request_fields", arm], buildinfo.request_fields(first))
    except ShapeError as error:  # a note must never cost a good answer
        ctx.store.update_run(["notes", "request_fields_error", arm], portable(str(error)[:300], ctx.work, ctx.repo))
    _NOTED.add(token)


ENDED_EARLY = ("turn_limit", "loop", "stalled")  # run_end exit words of a run that stopped before a final answer; the text printed so far (possibly none) is scored as it is


def fresh_dir(path: Path) -> Path:
    """An empty folder at `path`: whatever a previous ask left in it is removed, and the result is checked to be empty."""
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise FeedFailed(f"{path.name}: could not be emptied before the ask")
    return path


def ask_arm(ctx: Context, job: FeedJob, fed: dict[str, object], arm: str, servers: Servers) -> Result:
    question, mode, window = job.question, job.mode, job.window
    key = Key(question.id, mode, window, arm, ctx.background_jobs)
    built = job.built
    (ctx.work / "bench-settings.json").write_text(json.dumps(SETTINGS), encoding="utf-8")
    scratch = ctx.work / "scratch" / f"ask-{job.ident}"  # ONE path per feed: the arms ask it in turn, so the model reads the same path in every arm
    dump_name = f"req-{armsmod.ARMS.index(arm)}"
    cwd = fresh_dir(scratch / "cwd")  # the same path for every question of a shared feed, but never a file left by the previous ask
    copy = scratch / "store"
    cli = MarginCli(ctx.cli.bin, ctx.procs, ctx.cli.node, cwd, {**ctx.cli.env, **search_env(arm)}, ctx.cli.timeout)  # MARGIN_SEARCH: hybrid for the product arm, fts for the others
    run_start = datetime.now(UTC).isoformat(timespec="seconds")
    snap = _snapshot(ctx, cli, ctx.work / "stores" / job.ident, copy)
    snapshot_sha = content_sha256(copy)  # rows, not bytes: a checkpoint can change the file without changing the store
    embedding = ctx.embedding
    if arm == PRODUCT_ARM and (embedding is None or not embedding.url):
        raise FeedFailed("the hybrid-product arm needs the embedding server's URL for the store's --embedding-url (run.py starts one)")
    stack = cli.start_stack(servers.summary_url, None, ctx.repo, extra=store_extra(arm, copy, embedding.url if embedding else ""))
    retrieval: dict[str, object] = {"active": "fts5"}
    dump = scratch / dump_name
    shutil.rmtree(dump, ignore_errors=True)
    try:
        with contextlib.ExitStack() as hold:
            ask_url = stack.url
            hybrid: Hybrid | None = None
            if arm == "hybrid":  # `ask` talks to the proxy; the feed went straight to the store (it ranks nothing)
                if embedding is None:
                    raise FeedFailed("the hybrid arm needs an embedding model (run.py starts one)")
                hybrid = hold.enter_context(Hybrid(stack.url, embedding.dense))
                hybrid.index_store()
                ask_url = hybrid.url
            elif arm == PRODUCT_ARM and embedding is not None:  # no proxy: the store's own worker embeds the copy's queue; the first question waits for it
                waited = time.monotonic()
                final = wait_indexed(stack.url)
                retrieval = {**retrieval_record(embedding, final), "index_wait_seconds": round(time.monotonic() - waited, 1)}  # to check the 600 s limit against the real times over a long run
                ctx.store.update_run(["hybrid_product", "final_status", job.ident], final.as_record())
            asked = cli.run("ask", ["--store", ask_url, "--model", servers.chat_url, "--conv", built.question_chat, "--question", question.text,
                                    "--date", question.date, "--window", str(window), "--threshold", str(THRESHOLD), "--no-cwd",
                                    "--settings", str(ctx.work / "bench-settings.json"), "--dump-requests", str(dump), *armsmod.ask_flags(arm), *workspace_flag(ctx, built)])
            if hybrid is not None and embedding is not None:
                retrieval = {"active": "hybrid", "embedding_model": embedding.model, "embedding_sha256": embedding.sha256, "fusion": "RRF k=60, first 50 of each", **hybrid.report()}
    finally:
        cli.stop_stack(stack)
    answers = asked.of_kind("answer")
    ends = asked.of_kind("run_end")
    early = bool(ends) and get_str(ends[-1], "exit") in ENDED_EARLY  # a stop the model caused (turn limit, a loop, a stall) is a recorded outcome, never an infrastructure failure
    if not early and (asked.exit_code not in (0, 5) or not answers):
        detail = f"; run_end: {json.dumps(ends[-1], sort_keys=True)[:400]}" if ends else f"; events: {[e.get('event') for e in asked.events][-8:]}"
        raise AskFailed(f"margin-cli ask exited {asked.exit_code}" + ("" if answers else " with no answer event") + detail, asked.exit_code, asked.stderr)
    note_request_fields(ctx, arm, dump)
    result = _result(ctx, key, question, job, fed, arm, asked, snap, snapshot_sha, stack.argv, run_start, retrieval, dump)
    shutil.rmtree(scratch / "store", ignore_errors=True)
    ctx.store.write(key, result)
    return result


def _result(ctx: Context, key: Key, question: Question, job: FeedJob, fed: dict[str, object], arm: str, asked: CliRun, snap: CliRun, snapshot_sha: str,
            stack_argv: tuple[str, ...], run_start: str, retrieval: dict[str, object], dump: Path) -> Result:
    end = (asked.of_kind("run_end") or [{}])[-1]
    answer_event = (asked.of_kind("answer") or [{}])[-1]  # an ended-early run may have printed no answer text at all
    final_flag = answer_event.get("final")  # the CLI says whether the text is a real final answer or the last text before a stop; older CLIs do not send it
    compactions_raw = fed.get("compactions")
    feed_compactions = [as_dict_row(c) for c in compactions_raw] if isinstance(compactions_raw, list) else []
    failed = get_int(fed, "compaction_failed") + sum(get_int(e, "compactionFailed") for e in asked.of_kind("run_end"))
    seen = evidencemod.measure(question, dump)
    versions = {**ctx.versions, "cli_run_start": (asked.run_start() or {}).get("versions"), "background_jobs": False, "feed_background_jobs": ctx.background_jobs}
    if arm in armsmod.MEMORY_ARMS:
        versions["retrieval"] = retrieval
    feed_commands = fed.get("commands")
    feed_retries = fed.get("retries")
    ignored = fed.get("settings_ignored")
    names = fed.get("names")
    padded = fed.get("padded")
    return Result(
        schema=SCHEMA, run_id=ctx.run_id, config_hash=ctx.config_hash, run_start=run_start, qid=question.id, qtype=question.type, abstention=question.abstention,
        mode=job.mode, window=job.window, arm=arm, repeat=key.repeat, background_jobs=False, feed_background_jobs=ctx.background_jobs, answer=get_str(answer_event, "text"), exit=get_str(end, "exit", "no_run_end"), ended_early=get_str(end, "exit") in ENDED_EARLY, answer_final=final_flag if isinstance(final_flag, bool) else None,
        cli_exit_code=asked.exit_code, tool_calls=tool_calls_of([asked]), compactions=[*feed_compactions, *compactions_of("ask", asked)], compaction_failed=failed,
        feed_events=get_int(fed, "feed_events"), padded_turns=[str(p) for p in padded] if isinstance(padded, list) else [], prompt_n=get_int(answer_event, "promptN"),
        predicted_n=get_int(answer_event, "predictedN"), request_hashes=[get_str(e, "sha256") for e in asked.of_kind("request")],
        commands=[[str(w) for w in c] if isinstance(c, list) else [] for c in feed_commands] + [portable_argv(argv, ctx.work, ctx.repo) for argv in [snap.argv, stack_argv, asked.argv]]
        if isinstance(feed_commands, list) else [], ms={"feed": get_int(fed, "ms_feed"), "ask": asked.ms, "snapshot": snap.ms}, versions=versions,
        notes=armsmod.notes_for(question, job.window, arm) + ([f"the feed is shared with the other memory arm (feed group {job.group})"] if job.group == "memory" else []),
        evidence_live_at_question=seen.live, evidence_tool=seen.tool, retries=[str(r) for r in feed_retries] if isinstance(feed_retries, list) else [],
        settings_ignored=[{str(k): v for k, v in i.items()} for i in ignored if isinstance(i, dict)] + [{k: v for k, v in e.items() if k != "event"} for e in asked.of_kind("setting_ignored")]
        if isinstance(ignored, list) else [], feed_names={str(k): str(v) for k, v in names.items()} if isinstance(names, dict) else {},
        request_hashes_normalised=paths.normalised_request_hashes(dump, ctx.work, ctx.repo), snapshot_sha256=snapshot_sha, fed_store_sha256=get_str(fed, "fed_store_sha256"),
    )


def as_dict_row(value: object) -> dict[str, object]:
    return {str(k): v for k, v in value.items()} if isinstance(value, dict) else {}
