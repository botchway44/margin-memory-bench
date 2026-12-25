"""`python -m margin_bench.e2e.run`: feed LongMemEval questions through margin-cli and write one result file per question and arm.

    python -m margin_bench.e2e.run --cli <margin-cli>/dist/bin.js --work <folder outside the repo> --questions <longmemeval.json> --mode 1 --window 16384 \
        --arm margin|hybrid|hybrid-product|floor|oracle|paper-oracle[|a lane's arm] --background-jobs off [--ids q1,q2] [--servers fake --script script.json | --servers real] [--dry-run]

`--dry-run` lists what would run and what is already done; it starts nothing. A killed run is started again with the same command: finished files are skipped.
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from types import FrameType

from margin_bench import margin
from margin_bench.retrieval.longmemeval import Question, load
from margin_bench.retrieval.models import MODELS

from . import arms as armsmod
from . import asktools, buildinfo, lanes, memcheck, paper, paths, provenance
from . import servers as serversmod
from .arms import ARMS, MEMORY_ARMS
from .cli import MarginCli
from .hybrid import MODEL as HYBRID_MODEL
from .hybrid import Embedding, start_embedding
from .jsonx import as_list, as_str, get_int, get_str, parse_object
from .phases import MemorySettings, RunState, run_ask_phase, run_feed_phase
from .procs import ProcessManager
from .product import ARM as PRODUCT_ARM
from .product import SEARCH_ENV
from .redact import portable
from .results import Key, ResultStore
from .runner import Context, cli_commit
from .sampler import Sampler
from .servers import ServerSpec


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    lanes.load_installed()  # the arms of installed lanes (lanes.py) are offered beside the built-in ones
    p = argparse.ArgumentParser(prog="margin_bench.e2e.run", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cli", type=Path, default=Path(os.environ[margin.CLI_ENV]) if os.environ.get(margin.CLI_ENV) else None, required=not os.environ.get(margin.CLI_ENV), help="margin-cli's dist/bin.js (default: $MARGIN_CLI)")
    p.add_argument("--work", type=Path, required=True, help="work folder (results, feeds, logs); must be outside the repo")
    p.add_argument("--questions", type=Path, required=True, help="a LongMemEval json file")
    p.add_argument("--mode", type=int, choices=(1, 2), action="append", required=True)
    p.add_argument("--window", type=int, action="append", required=True, help="tokens; repeat the flag for several windows")
    p.add_argument("--arm", action="append", default=None, help=f"one of {lanes.all_arms()} (single-call arms come from installed lanes)")
    p.add_argument("--background-jobs", choices=("on", "off"), default="off", help="the store's model jobs (page summaries, model pins, summary-tree upgrades): off for determinism. `on` applies to the FEED phase only (an idle chat-model stand-in answers the store's idle probe, and the jobs are drained before the store stops); the ask phase always runs with them off")
    p.add_argument("--drain-timeout", type=float, default=3600.0, help="with --background-jobs on: seconds to wait per feed for the jobs to finish; a timeout is recorded as drain_timeout in the fed marker and run.json notes")
    p.add_argument("--ids", default="", help="comma-separated question ids (default: all)")
    p.add_argument("--subset", type=Path, help="a subset file (fixtures/subset-36.json): its `ids` are the questions to run (added to --ids)")
    p.add_argument("--servers", choices=("fake", "real"), default="real")
    p.add_argument("--script", type=Path, help="the scripted model's script (fake servers)")
    p.add_argument("--qwen", type=Path, help="the chat model file (real servers; default: the owner's run.sh path)")
    p.add_argument("--summary-model", type=Path, help="the summary model file (real servers)")
    p.add_argument("--summary-ngl", type=int, default=99, help="GPU layers of the summary model (99 = all, the default; 0 = run it on the CPU)")
    p.add_argument("--skip-memcheck", action="store_true", help="start the real servers even when the memory pre-flight refuses")
    p.add_argument("--memory-margin-gb", type=float, default=memcheck.DEFAULT_MARGIN_GB, help="room kept free on top of the model file sizes (default 4)")
    p.add_argument("--swap-limit-percent", type=int, default=memcheck.DEFAULT_SWAP_PERCENT, help="refuse when swap used is above this share of swap total (default 80)")
    p.add_argument("--skip-swapcheck", action="store_true", help="skip only the swap check (macOS gives swap back slowly), keeping the RAM and GPU checks")
    p.add_argument("--max-swap-used-gb", type=float, default=memcheck.DEFAULT_MAX_SWAP_USED_GB, help="swap is refused only when used is above BOTH the share below and this many GB (default 8)")
    p.add_argument("--min-free-disk-gb", type=float, default=memcheck.DEFAULT_MIN_FREE_DISK_GB, help="refuse to start with less free disk than this where --work is (default 50; 0 = no check)")
    p.add_argument("--repo", "--margin-repo", dest="repo", type=Path, help="a Margin checkout whose store/ margin-cli stack runs (default: $MARGIN_REPO, else the one holding the CLI)")
    p.add_argument("--s5", action="store_true", help="use the margin-cli flags of slice S5 (ingest --workspace); off until S5 is merged")
    p.add_argument("--node", default="node", help="the node program; a real run resolves it to an absolute path and records it in run.json's notes")
    p.add_argument("--expect-max-turns", type=int, default=None, help="refuse to start unless the CLI's built-in turn limit (DEFAULT_MAX_TURNS in dist/cli.js) equals this; recorded in the config")
    p.add_argument("--phase", choices=("feed", "ask", "both"), default="both", help="feed: build the stores with the summary model alone; ask: answer from copies of them with the chat model; both: feed then ask, window by window")
    p.add_argument("--order", choices=("forward", "reverse"), default="forward", help="question AND arm order (reverse: last question first, hybrid before margin); repeat 2 of a run uses reverse (recorded in run.json)")
    p.add_argument("--retry-failed", action="store_true", help="run again the questions a earlier run dropped after two failed attempts (a record in failed/)")
    p.add_argument("--chat-tools", default=",".join(asktools.DEFAULT), help="the chat model's llama-server tools in the ask phase (default: the plan's three read-only file tools; 'none' offers no file tool). A write or shell tool is refused")
    p.add_argument("--paper-max-tokens", type=int, default=None, help="answer limit of the single-call arms (default: the lane's own, 4096 for LongMemEval); a thinking model needs more than the 100 some papers use")
    p.add_argument("--control-sample", type=int, default=None, help="a lane's control arms run for this many of its questions (every variant of each), chosen by a fixed seed from the questions given")
    p.add_argument("--allow-revealing-path", action="store_true", help="accept a --work path that holds a word the model should not read (margin, bench, lme, pilot, ...); the model sees the fed store's path")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def embedding_sha256() -> str:
    """sha256 of the embedding model file the hybrid arms use ('absent' when it is not on this machine); in the config for every invocation, so the hash does not depend on the arms."""
    model_file = MODELS[HYBRID_MODEL].path()
    return serversmod.sha256_cached(model_file, serversmod.default_hash_cache()) if model_file.is_file() else "absent"


def inside_repo(path: Path) -> bool:
    folder = path.resolve()
    return any((p / ".git").exists() for p in [folder, *folder.parents])


def selected(questions: list[Question], ids: str) -> list[Question]:
    if not ids:
        return questions
    wanted = [i for i in ids.split(",") if i]
    by_id = {q.id: q for q in questions}
    missing = [i for i in wanted if i not in by_id]
    if missing:
        raise SystemExit(f"unknown question id(s): {missing}")
    return [by_id[i] for i in wanted]


def subset_ids(path: Path) -> list[str]:
    found = as_list(parse_object(path.read_text(encoding="utf-8"), str(path)).get("ids"), f"{path}: ids")
    return [as_str(i, f"{path}: an id") for i in found]


def _terminate(_signum: int, _frame: FrameType | None) -> None:
    """SIGTERM and SIGHUP (a closed terminal) end the run like Ctrl-C does, so the `with ProcessManager` block stops every child by PID on the way out."""
    raise KeyboardInterrupt


def install_signal_handlers() -> None:
    for number in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, _terminate)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    arms: list[str] = args.arm or ["margin"]
    for arm in arms:
        if arm not in lanes.all_arms():
            raise SystemExit(f"arm {arm!r} is not built yet (built: {lanes.all_arms()})")
    if inside_repo(args.work):
        raise SystemExit(f"--work {args.work} is inside a git checkout: results, request dumps and stores belong outside the repo")
    chat_tools = asktools.parse(args.chat_tools)
    try:
        asktools.check_read_only(chat_tools, [flag for arm in arms for flag in armsmod.ask_flags(arm)])
    except asktools.ToolsRefused as error:
        raise SystemExit(f"refused to start: {error}") from error
    background = args.background_jobs == "on"
    ids = ",".join(x for x in (args.ids, ",".join(subset_ids(args.subset)) if args.subset else "") if x)
    questions = selected(load(args.questions), ids)
    try:
        for q in questions:
            lanes.lane_of(q)  # two lanes claiming one question: refuse now, not with a traceback in the middle of the plan
    except lanes.LaneError as error:
        raise SystemExit(f"refused to start: {error}") from error
    revealing = paths.revealing_words(args.work, [lane for lane in lanes.lanes() if any(lane.claims(q) for q in questions)])  # a lane's words count only when the lane claims a question of this run
    if revealing and not args.allow_revealing_path:
        raise SystemExit(f"--work {args.work} holds {revealing}: the model reads the fed store's path in its chat text, so it would learn this is a benchmark. Use a neutral folder (for example ~/w/a) or pass --allow-revealing-path")
    if revealing:
        print(f"WARNING: --work {args.work} holds {revealing}; the model will read these words in the fed store's path (--allow-revealing-path)", flush=True)
    if args.order == "reverse":
        questions = questions[::-1]  # repeat 2 runs the questions last to first, so the second run's cache and drift effects are not the first run's
        arms = arms[::-1]  # and the arms in the opposite order (forward: margin before hybrid, reverse: hybrid before margin)
    control = paper.control_ids(questions, args.control_sample) if args.control_sample is not None else None
    lane_note = paper.preflight(questions, arms, args, control)
    too_long = paper.find_too_long(questions, arms, list(args.window), args.paper_max_tokens, control)  # a prompt that does not fit is a failed arm, not a refused run
    unfit = {(t.qid, t.window, t.arm) for t in too_long}
    store = ResultStore(args.work)
    # floor and oracle are one chat and paper-oracle is one call: they have no Mode, so they run once, as Mode 1
    plan = [(q, m, w, a) for w in args.window for a in arms for m in (sorted(set(args.mode)) if a in MEMORY_ARMS else [1]) for q in questions if (q.id, w, a) not in unfit and (not paper.is_single_call(a) or paper.wanted(q, a, control))]
    keys = {t: Key(t[0].id, t[1], t[2], t[3], background) for t in plan}
    records = [] if args.retry_failed else store.failed_records()
    by_id = {q.id: q for q in questions}
    alone = [(r, q is not None and paper.drops_alone(q, get_str(r, "arm"))) for _, r in records for q in [by_id.get(get_str(r, "qid"))]]
    gone: set[tuple[str, int, int]] = {(get_str(r, "qid"), get_int(r, "mode"), get_int(r, "window")) for r, solo in alone if not solo}  # per (question, mode, window) cell
    gone_arms: set[tuple[str, int, int, str]] = {(get_str(r, "qid"), get_int(r, "mode"), get_int(r, "window"), get_str(r, "arm")) for r, solo in alone if solo}  # a lane's single-call arm drops only itself
    dropped = [t for t in plan if ((t[0].id, t[1], t[2], t[3]) in gone_arms if paper.drops_alone(t[0], t[3]) else (t[0].id, t[1], t[2]) in gone) and not store.done(keys[t])]
    todo = [t for t in plan if not store.done(keys[t]) and t not in dropped]
    print(f"{len(plan)} runs, {len(plan) - len(todo) - len(dropped)} finished, {len(todo)} to do" + (f", {len(dropped)} dropped (failed twice; --retry-failed runs them again)" if dropped else ""), flush=True)
    if lane_note:
        print(lane_note, flush=True)
    for window in sorted({t.window for t in too_long}):
        print(f"{sum(1 for t in too_long if t.window == window)} prompt(s) too long for the window {window} (estimated; recorded in failed/ as prompt_too_long, the other runs go on)", flush=True)
    if args.dry_run:
        for q, m, w, a in todo:
            print(f"would run {q.id} mode {m} window {w} arm {a} background-jobs {args.background_jobs}")
        return 0
    spec = ServerSpec("fake", args.script) if args.servers == "fake" else ServerSpec("real", None, *(p for p in (args.qwen, args.summary_model) if p), summary_ngl=args.summary_ngl, chat_tools=chat_tools)
    mem = MemorySettings(int(args.memory_margin_gb * memcheck.GB), args.swap_limit_percent, args.skip_memcheck, args.skip_swapcheck, int(args.max_swap_used_gb * memcheck.GB), int(args.min_free_disk_gb * memcheck.GB))
    models: dict[str, object] = {"kind": spec.kind}
    cache = serversmod.default_hash_cache()  # one cache for every run, outside the work folder (its keys hold absolute paths)
    inputs: dict[str, object] = {"dataset": provenance.dataset_info(args.questions, cache)}
    if spec.kind == "real":
        models.update({"qwen_sha256": provenance.model_shas(spec.qwen, cache), "summary_sha256": provenance.model_shas(spec.summary_model, cache)})
        inputs["llama_server"] = provenance.llama_server_info()
    else:
        inputs["llama_server"] = {"path": "fake", "version": "fake"}
    if spec.kind != "real" and args.script:
        models["script"] = args.script.name
    commit = cli_commit(args.cli)
    repo = args.repo or (Path(os.environ[margin.REPO_ENV]) if os.environ.get(margin.REPO_ENV) else None)
    node = args.node
    if spec.kind == "real":
        try:
            ui = buildinfo.check_layout(args.cli)
        except buildinfo.BuildLayoutError as error:
            raise SystemExit(f"refused to start: {error}") from error
        repo = repo or ui.parent
        node = shutil.which(args.node) or args.node
        if not Path(node).is_absolute():
            raise SystemExit(f"refused to start: --node {args.node!r} was not found on the PATH")
    build = {**buildinfo.bench_source(), **buildinfo.cli_build(args.cli, node), **buildinfo.margin_state(repo)}  # in the hash: the benchmark source, the Margin build and whether its checkout is dirty, Node
    if spec.kind == "real":
        build["embedding_sha256"] = embedding_sha256()
        if build["max_turns"] is None:
            raise SystemExit("refused to start: the CLI's DEFAULT_MAX_TURNS could not be read from dist/cli.js (a Margin build this runner does not understand)")
    if args.expect_max_turns is not None:
        build["expect_max_turns"] = args.expect_max_turns
        if build["max_turns"] != args.expect_max_turns:
            raise SystemExit(f"refused to start: the CLI's turn limit is {build['max_turns']}, --expect-max-turns says {args.expect_max_turns}")
    config: dict[str, object] = {"schema": 1, "cli_commit": commit, "models": models, "dates": "none", "threshold": 0.7, "s5": args.s5, "order": args.order, "ask_tools": asktools.record(chat_tools, ARMS), **build, **inputs, **({"feed_background_jobs": True} if background else {}), **({"paper_max_tokens": args.paper_max_tokens} if args.paper_max_tokens is not None else {}),
                                **({"lanes": lanes.settings_of(questions), "control_sample": args.control_sample} if lanes.claiming(questions) else {})}  # a LongMemEval run records neither: its hash is unchanged
    digest = store.check_config(config)
    store.update_run(["notes", "machine"], {**buildinfo.machine_notes(), **buildinfo.bench_git(), "node_path": portable(node, args.work, repo)})  # published with run.json: the home folder becomes ~  # not in the hash: a reboot or an update changes them and the run is still the same run
    if lanes.claiming(questions):
        store.update_run(["notes", "lane_questions"], lanes.claiming(questions))  # how many of this invocation's questions each lane claims (not in the hash: invocations may select other questions)
    store.update_run(["arm_order"], arms)  # the order this invocation runs the arms in (not part of the settings hash: invocations of one work folder may run other arms)
    versions: dict[str, object] = {"margin_cli_commit": commit, "models": models, **inputs, "python": sys.version.split()[0],
                                   **margin.provenance(repo, args.cli)}  # margin_repo_commit (git -C $MARGIN_REPO rev-parse HEAD) and margin_cli_version, in every result file
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    for over in too_long:
        store.write_failed(Key(over.qid, 1, over.window, over.arm, background), over.record(run_id))
    install_signal_handlers()
    with ProcessManager(args.work / "logs" / run_id) as procs:
        wants_embedding = ("hybrid" in arms or PRODUCT_ARM in arms) and todo and args.phase != "feed"
        embedding: Embedding | None = start_embedding(procs, args.work) if wants_embedding else None  # one CPU embedding server for the ask phases
        if embedding is not None and PRODUCT_ARM in arms:
            store.update_run(["hybrid_product"], {"arm": PRODUCT_ARM, SEARCH_ENV: "hybrid", "embedding_model": embedding.model, "embedding_file": embedding.file,
                                                  "embedding_sha256": embedding.sha256, "embedding_server_version": embedding.server_version})
        ctx = Context(MarginCli(args.cli, procs, node), procs, store, args.work, run_id, digest, versions, background, args.s5, args.repo, embedding, args.paper_max_tokens, drain_timeout=args.drain_timeout)
        sampler, state = Sampler(store), RunState(dropped=gone, dropped_arms=gone_arms)
        for window in args.window:
            log_dir = args.work / "logs" / run_id / f"servers-{window}"
            if args.phase in ("feed", "both"):
                run_feed_phase(ctx, spec, window, todo, state, mem, log_dir)
            if args.phase in ("ask", "both"):
                run_ask_phase(ctx, spec, window, todo, state, mem, sampler, log_dir)
    if state.waiting:
        print(f"{state.waiting} run(s) wait for their feed: run --phase feed first", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
