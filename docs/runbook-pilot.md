# Runbook: the S6 pilot

The pilot answers one question before the 50-hour full runs start: **does the whole chain work on a real model, and how long and how big is it?** It uses 3 questions, a real Qwen4 chat model, the small summary model and a judge. Plan: `docs/plans/longmemeval-adapter.md` (sections 2, 4, 5, 7 row S6, 8).

How to read this page: **[checked]** = I ran it (most often with `--dry-run` or by reading the code). **[guess]** = an estimate the pilot replaces. **[not run]** = I could not run it, with the reason. The 2026-12-23 prep run (section 10) ran the chain for real on the numbers it quotes; anything not marked there is still the original reading of the code.

## 1. What the pilot runs

Questions (3, drawn from the 36 in `src/margin_bench/e2e/fixtures/subset-36.json`; my pick is the first sorted id of each type, **the owner may change it**):

| Id | Type | Sessions in the haystack |
|---|---|---|
| `19b5f2b3` | single-session-user | 43 |
| `1c549ce4` | multi-session | 45 |
| `6613b389` | temporal-reasoning | 41 |

Conditions, once per repeat (the pilot has two repeats, so everything runs twice):

| Group | Mode | Window | Arms | Runs [checked: `--dry-run`] |
|---|---|---|---|---|
| A | 1 (one long chat) | 16K (16384) | margin (FTS5), floor | 6 |
| B | 1 | 64K (65536) | margin, hybrid, floor, oracle | 12 |
| C | 2 (one chat per session) | 32K (32768) | margin | 3 |

That is 21 runs per repeat and 42 in all. Floor and oracle have no Mode, so they run as Mode 1 (`run.py`). Hybrid is on one window only (64K, the cheapest feed). The paper-oracle arm is one cheap llama-server call and is not in the pilot; add `--arm paper-oracle` to group B if you want it.

## 2. The servers and what they need

`run.py` starts and stops its own model servers, one pair per window, on free ports. It never uses 8123, 8124, 6026 or 8888 (the process manager refuses those in any command line, in `procs.py`). You start only the judge by hand (section 5).

| Server | Started by | Model file (size) | Context | Command line (from `servers.py`, `hybrid.py`) | Port |
|---|---|---|---|---|---|
| Chat (Qwen4), ask phase only | `run.py`, one per window | `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` and shards 2 and 3: **32.9 GB** together (10.9 MB, 28.0 GB, 4.9 GB) [checked: `ls`] | the window | `llama-server -m <shard 1> --host 127.0.0.1 --port <free> -c <W> -np 1 -ngl 99 -fa on --cache-type-k q8_0 --cache-type-v q8_0 -b 2048 -ub 2048 --jinja --no-reasoning-preserve --cache-ram 0 --tools read_file,file_glob_search,grep_search --seed 20261217` | free, picked per run |
| Summary (gemma), feed phase on the GPU, ask phase on the CPU | `run.py`, one per phase and window | `gemma-4-E4B-it-Q3_K_S.gguf`, **3.86 GB** [checked] | 32768 | `llama-server -m <gguf> --host 127.0.0.1 --port <free> -c 32768 -np 1 -ngl <99 in the feed phase, 0 in the ask phase> -fa on --jinja --cache-ram 0 --temp 0 --seed 20261217` | free |
| Embedding (hybrid only) | `run.py`, once per run | `bge-small-en-v1.5-q8_0.gguf` (about 37 MB) in `~/margin-bench-data/models/`, checksum in `SHA256SUMS` there [checked: file is listed] | 8192 | `llama-server -m <gguf> --embedding -ngl 0 -t 4 -c 8192 -b 4096 -ub 4096 --host 127.0.0.1 --port <free> --no-webui` (CPU only) | free |
| Judge (Qwen4 again) | **you**, after the answers (section 5) | same Qwen4 file | 8192 | `llama-server -m <shard 1> --host 127.0.0.1 --port <free> -c 8192 -np 1 -ngl 99 -fa on --jinja --temp 0 --seed 20261217` | free |

Things the code does that differ from the plan, so the pilot reads them as they are:
- `servers.py` passes `--cache-ram 0` to BOTH servers (the plan's determinism flag) and an explicit `--jinja` to the chat server. The byte-identity check (section 6) still decides whether more is needed.
- **Use Margin's own `llama-server` binary, first on the PATH** (`export PATH=$HOME/.local/share/llama.cpp/bin:$PATH`). The Homebrew build (12774) cannot load Qwen4: `unknown pre-tokenizer type: 'qwen4'` [measured 2026-12-18]. Margin's build reports `1.1.1-dev (build 1, commit c3e91d6)`. The run records the resolved path and the `--version` text of the `llama-server` it used in `run.json` and in every result file.
- The first real start found that 8% of LongMemEval-S sessions open with an assistant message; `feed.py` now gives such a turn an empty user line before it (listed in `padded_turns`).
- **Measured 2026-12-18: Qwen4 plus the gemma summary server at the same time ran out of GPU memory** (`Insufficient Memory ... kIOGPUCommandBufferCallbackErrorOutOfMemory`) on this 48 GB Mac with the owner's Qwen4 stopped and swap already 17 to 21 GB used; the chat server then answered every request with `Compute error`. The Qwen4 process alone was 18.6 GB resident. The feed/ask split below fixes it (Qwen4 and gemma-on-the-GPU are never loaded together). Resident sizes seen since: Qwen4 12.7 GB (the owner's, on 8123), 18.6 GB (the first pilot try) and 22.8 GB (the owner's, 2026-12-23): they differ with the build, the KV cache and how much of the mapped file is touched, so read the measured peak in `run.json`, not these.
- **Feed, then ask (owner, 2026-12-18).** Each window runs in two phases: FEED starts only the summary model (gemma, on the GPU), builds every store the window needs and stops it; ASK starts Qwen4 with the summary model on the CPU (`-ngl 0`) and asks from a snapshot copy of each fed store. Qwen4 and gemma-on-GPU are never loaded together, which removes the out-of-memory above. `--phase feed|ask|both` (default both) runs the pilot in two sittings; a crash between the phases resumes at ask without refeeding. Before each phase a pre-flight checks that phase's models against free memory, the GPU (models loaded on the GPU plus a KV estimate against the Metal wired limit, `iogpu.wired_limit_mb`, or 75% of RAM when it is 0), swap (refused only when above BOTH `--swap-limit-percent` and `--max-swap-used-gb`) and free disk (`--min-free-disk-gb`, default 50). `--skip-memcheck` skips the memory checks, `--skip-swapcheck` skips only swap (macOS gives swap back slowly), `--memory-margin-gb` tunes the margin. If `vm_stat` or `sysctl` cannot be read the run stops with a message. The window servers are stopped at the end of each phase, so several windows in one invocation no longer leave Qwen4 servers up.
- The margin, hybrid and hybrid-product arms ask copies of the SAME fed store; floor and oracle have their own.
- **`hybrid-product` arm (S6, C-445): needs a Margin with the store's hybrid search (S4) and the `margin-cli stack --embedding-url` pass-through (branch `feature/hybrid-search-wire-final` has both).** No proxy: the copy is started with `MARGIN_SEARCH=hybrid` and `--embedding-url <the bench's bge-small server>`, and `ask` waits (`product.wait_indexed`, `GET /api/search/hybrid/status`, queues empty and model ready on two polls in a row, default 3600 s) before the first question. Every other arm's stack gets `MARGIN_SEARCH=fts` written explicitly. The fed store is the shared one (fed with words only; the store queues every message and page anyway, so the copy backfills at its start). run.json `hybrid_product` and each result's `versions.retrieval` record the arm, `MARGIN_SEARCH`, the embedding file name and sha256, the embedding server version and the final status counts.
- Background model jobs are off the way the plan says (2d): `run.py` starts the store without `--model`, so page summaries, tree upgrades and the pin observer cannot run. It ALSO passes `--background-jobs off` to every `margin-cli stack` (Margin PR #914, in the pinned commit): without it the store's pin observer waits 20 s for an idle chat model before every long user turn, and a 16K feed took about two hours instead of minutes [measured 2026-12-23].
- The run records which `llama-server` ran (path and version) and the sha256 of EVERY model shard (Qwen4's three, gemma, bge-small) in `run.json` and in each result file's `versions`; a resume under a different build or model is refused by the configuration hash.

### Memory on a 48 GB Mac

The Mac has 48 GB and is often already paging; the owner's Qwen4 on 8123 held 12.7 GB resident (plan, section 8) and 22.8 GB on 2026-12-23. **The pilot is run with the owner's Qwen4 STOPPED** (the table's right-hand column); the left-hand column is kept only as the reason why. The Qwen4 file is 32.9 GB; the model is mapped from disk, so a second server may share those pages **[not verified: the pilot measures it]**.

| | With the owner's Margin Qwen4 loaded | With it stopped |
|---|---|---|
| Pilot Qwen4 server | 2 to 3 GB extra if pages are shared; about 35 GB if not **[guess]** | about 13 to 15 GB (weights as the app loads them) plus KV **[guess]** |
| KV cache at 16K / 64K | 0.2-0.3 / 0.7-1.3 GB **[guess, from the plan's per-token sizes]** | same |
| gemma summary server | about 5 GB [guess] | about 5 GB |
| bge-small (CPU) | under 0.2 GB | under 0.2 GB |
| Judge (a second Qwen4 process, run alone after the answers) | as the chat server | as the chat server |
| Verdict | **may page heavily; the owner's chats slow down and so does the run** | the recommended way for anything past the pilot |

The pilot first runs **with the owner's Qwen4 still loaded** only if the owner agrees (see the checklist); that is how the sharing question gets measured. If the Mac starts paging hard (see section 6, memory), stop, unload the owner's model yourself, and rerun.

Disk: the work folder holds request dumps, logs, fed stores and store copies. The data volume had 88 GiB free on 2026-12-18 and about 36 GiB on 2026-12-23 (96% used) [checked: `df`]. The pilot needs a few GB; the pre-flight wants 50 GB free by default, so on a nearly full disk pass `--min-free-disk-gb 10`. Check `df -h ~` before the run.

## 3. Before the run: the checklist (tick every line before saying "go")

- [ ] **Margin's Qwen4 on 8123:** stopped (recommended) / left loaded (only for the sharing measurement). Say which: ______. The pilot never starts or stops it; the owner does.
- [ ] Free disk at least `--min-free-disk-gb` (default 50, use 10 when the disk is nearly full): `df -h ~` shows ______ (`run.py` refuses below it, measured where `--work` is).
- [ ] No other heavy job on the machine (a test suite, a build). The pilot is timed.
- [ ] A Margin checkout at the **pinned commit** (section 4) with `margin-cli` built; its commit is written down: ______.
- [ ] Node 24 on the PATH (`/opt/homebrew/opt/node@24/bin`); `uv` and `llama-server` found (`command -v`).
- [ ] Model files present, with their checksums noted (the run records the sha256 of every shard in `run.json`: Qwen4's 3 shards, gemma, bge-small; hashing the 33 GB takes a few minutes the first time and is cached).
- [ ] `~/margin-bench-data/longmemeval/longmemeval_s_cleaned.json` has sha256 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442` (the subset file's `dataset_sha256`).
- [ ] The three pilot ids are the ones to run (section 1).
- [ ] The work folders `~/w/r1` and `~/w/r2` do not exist yet (outside any git checkout, and with a NEUTRAL path: `run.py` refuses a `--work` path holding margin, bench, lme, pilot, longmemeval, oracle, floor or hybrid, because the store writes its folder into the chat text the model reads).
- [ ] The owner has read the "how to stop" paragraph (section 7).

## 4. Prepare the command line tool

`margin-cli` is built from a detached checkout so nothing touches the owner's running Margin clone. Pin the commit once and use it for both repeats.

```bash
export PATH=/opt/homebrew/opt/node@24/bin:$PATH
git -C <the Margin clone> fetch origin
git -C <the Margin clone> worktree add --detach "$HOME/margin-pilot-cli" 41129b56723d04f522834da906abb40e6447c2dc   # the commit the 2026-12 runs used; for a new run use a fresh folder name and write the commit you choose down: it is the pin
cd "$HOME/margin-pilot-cli/ui/apps/margin-cli"
(cd ../../lib/harness && npm ci) && (cd ../../lib/agent-core && npm ci) && npm ci
npm run build:all
```

`origin/main` is a moving branch, not a pin: resolve it once to a commit (above), check out that commit detached, and use only that checkout for every run. At the pinned commit `origin/main` already holds #910 (S5: `--workspace`, `stack --data-dir`, `snapshot`), which Mode 2 uses. `npm run check` (which builds both libraries and type-checks) ran clean on a fresh checkout of the same code [checked]; `npm run build:all` ran clean on the 2026-12-23 pin (section 10). After the build, `ls dist/bin.js` must exist.

Environment for every command below:

```bash
export PATH=/opt/homebrew/opt/node@24/bin:$PATH
export MARGIN_REPO="$HOME/margin-pilot-cli"
export MARGIN_CLI="$MARGIN_REPO/ui/apps/margin-cli/dist/bin.js"
export LME="$HOME/margin-bench-data/longmemeval/longmemeval_s_cleaned.json"
export IDS=19b5f2b3,1c549ce4,6613b389
cd <this repo>
```

## 5. The commands

`run.py` has no repeat flag; the second repeat is the same commands run again in a fresh work folder, and the two are compared (section 6). The two repeats run in two work folders, `--work ~/w/r1` and `--work ~/w/r2` (neutral names, outside every repo, and the later steps name them directly: no `mv`). The model can read its work path, so the raw request hashes of the two repeats differ by that path; `compare_repeats` also reports the hashes after the path is normalised, and that is the number to read. (If you want raw byte-identity, run both repeats at one path and `mv` it between them; the pilot did not.) Inside one work folder the three invocations share one settings hash (`--s5` and the models are the same in all three), so they may share it.

Repeat 1 (for repeat 2 run the same block again, with `WORK="$HOME/w/r2"`, and add `--order reverse` to every command: repeat 2 runs the questions last to first):

```bash
export WORK="$HOME/w/r1"   # repeat 2: "$HOME/w/r2"
# the flags this Mac needs (see section 2): Margin's llama-server first on the PATH, the real servers, swap is stale after a heavy night, a nearly full disk
FLAGS="--servers real --skip-swapcheck --min-free-disk-gb 10 --background-jobs off --s5"   # on this Mac the ask phase also needs --skip-memcheck (with the owner's OK): the memory pre-flight counts the whole 33 GB Qwen4 file although it is mapped from disk, so it refused every group (section 10), whatever iogpu.wired_limit_mb is

# Group A: Mode 1, 16K
uv run python -m margin_bench.e2e.run --work "$WORK" --questions "$LME" --ids $IDS \
  --mode 1 --window 16384 --arm margin --arm floor $FLAGS   # add --phase feed, then --phase ask, for two sittings

# Group B: Mode 1, 64K, with the hybrid arm
uv run python -m margin_bench.e2e.run --work "$WORK" --questions "$LME" --ids $IDS \
  --mode 1 --window 65536 --arm margin --arm hybrid --arm floor --arm oracle $FLAGS

# Group C: Mode 2, 32K
uv run python -m margin_bench.e2e.run --work "$WORK" --questions "$LME" --ids $IDS \
  --mode 2 --window 32768 --arm margin $FLAGS
```

Add `--dry-run` to any of them first: it lists what would run and starts nothing [checked: the three give 6, 12 and 3 runs, 0 finished]. A killed run is started again with the same command; finished result files are skipped.

Where results land: `<WORK>/results/bg-off/mode<M>/<window>/<arm>/<qid>.r1.json` (one file per answer, written whole), logs in `<WORK>/logs/<run_id>/` (`summary-*.log`, `chat-*.log`, `cli-*.err.log`, per-window `servers-<W>/` holds server logs; `*requests.jsonl` request logs exist only for the FAKE servers, the real ones log to `chat-*.log`/`summary-*.log`), fed stores in `<WORK>/stores/` (kept: they are what a resume asks from), settings and the memory samples in `<WORK>/run.json`. Model and dataset checksums are cached in `~/.cache/margin-bench/hashes.json` (keyed by path, size and mtime; never inside a work folder), so a repeat in a new folder does not read 33 GB again. A question that failed twice leaves `<WORK>/failed/...json` and no result.

**Judge, after both repeats** (the answerers are stopped by then):

```bash
JPORT=$(python3 -I -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')
llama-server -m "$HOME/.lmstudio/models/ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf" \
  --host 127.0.0.1 --port "$JPORT" -c 8192 -np 1 -ngl 99 -fa on --jinja --temp 0 --seed 20261217 \
  > "$WORK/judge-server.log" 2>&1 &
JPID=$!   # write this number down
until curl -fs "http://127.0.0.1:$JPORT/health" >/dev/null; do sleep 5; done
uv run python -m margin_bench.e2e.judge_run --work "$WORK" --questions "$LME" --judge-url "http://127.0.0.1:$JPORT" \
  --judge-model "$HOME/.lmstudio/models/ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
kill "$JPID"          # that PID only
```

(Run it once per repeat, with `WORK` set to `~/w/r1` and then `~/w/r2`. The judge is the SAME Qwen4 model that answered, so it grades its own answers: hand-check a sample, see section 6.) `judge_run` refuses a URL on a live port (exit 4) [checked by reading the code]. Verdicts go to `<WORK>/judged/...`; the MODEL gives every label (the pre-check is stored beside it as a cross-check, and its disagreements are listed in the report); an unusable reply is an `error` verdict that is counted and left out (`--retry-errors` asks it again). Tables, if wanted: `uv run python -m margin_bench.e2e.report --work "$WORK" --out "$WORK/report"`.

## 6. What to measure, and where to read it

| Measure | Where | How |
|---|---|---|
| Minutes per summary | `cli-*.err.log` and the result file's `ms.feed` and `compactions[]`; the gemma server's `summary-*.log` | `ms.feed` divided by the number of compactions; compare with the plan's guess of about 1 minute per summary |
| Minutes per ask | result file `ms.ask` | per arm and window |
| Memory high-water mark | `memory.<window>` in `<WORK>/run.json`: the chat server's resident size and swap at the start of the ask phase and after each question, with the peak | read it; `memory_pressure` before and after is still worth a look |
| `prompt_n` against the CLI's estimate at 16K | result file `prompt_n` (what the server counted) against `compactions[].tokensBefore` and the floor arm's estimate | if `prompt_n` is above the window, 16K overflows: stop and report. Floor's allowance for system text and tools (3,000 tokens) was measured only with the scripted tools |
| Byte-identity of repeats | `python -m margin_bench.e2e.compare_repeats -a "$HOME/w/r1" -b "$HOME/w/r2"` | answer equality, request-hash equality (raw and after the work path is normalised), the verdict flip rate and the two question orders; all 21 pairs equal means one repeat is enough for the full runs |
| Judge agreement | every pilot answer, by the owner | `python -m margin_bench.e2e.handlabel export --work "$WORK" --questions "$LME" --out <folder> --all`, fill `labels-template.csv` (save as `labels.csv`), then `report --hand-labels <folder>` |
| Did the ask phase's file tools hit the fed store? | result files, `tool_calls[]` of the first ask-phase results | `ask` on an existing chat resolves file paths against the working folder written at feed time (the fed store's folder), not the per-arm copy (margin-cli `ask.ts`). The tools are read-only by design (a write or shell tool refuses the run; the tool set per arm is in `run.json` `config.ask_tools`). Look for `isError` or `refused` on `read_file` and `grep_search` calls: `python3 -c` over the result files, or open a few. A refusal there is fine and expected; a successful read of the fed store's folder is harmless but should be noted |
| Did `--temp`/`--seed` really apply? | the byte-identity row above | the plan marks this **[not verified]**: the summary server's sampling comes from its flags only |

## 7. How to stop everything (by PID, never by name)

- Normal end, Ctrl-C or SIGTERM to `run.py`: it stops every server it started, by process group, and exits [checked by reading `procs.py` and `run.py`].
- If the shell was closed and something is left: list only the pilot's processes, for example `ps -axo pid,command | grep -E "llama-server|margin-cli|chatstore" | grep -E "$HOME/w/|margin-pilot-cli"`, check each command line shows a pilot port or folder, then `kill <that pid>`. **Never** `pkill` or `killall`, and never touch the process on 8123 or 8124 (the owner's Margin).
- After a HARD kill (SIGKILL, a crash, a power cut) the children run in their own sessions and survive, holding up to 33 GB. Each invocation keeps `<WORK>/logs/<run_id>/pids.json` (pid, name and command line of every live child). Read it, check each command line shows a port or folder of this run, `kill <pid>` each one, then confirm with `lsof -nP -iTCP -sTCP:LISTEN | grep llama-server` that nothing of the run is left. Never `pkill`.
- The judge: `kill $JPID` (section 5).
- Afterwards: `git -C <the Margin clone> worktree remove "$HOME/margin-pilot-cli"` when you are done with it.

## 8. Go / no-go

Read after both repeats and the judge. "Proceed" needs every green row.

| Result | Meaning |
|---|---|
| All 42 runs have `cli_exit_code` 0 and a normal `exit` word in the result file (the CLI's own end-of-run word; read a few to see it), no compaction failure (CLI exit code 5 is kept and flagged, never retried), every child PID gone afterwards | green: the chain works |
| `prompt_n` never above the window at 16K | green. If above: **fix the floor/threshold rule first** (the 16K plan in section 2c assumes the CLI's estimate holds) |
| 21 of 21 repeat pairs byte-identical | ANSWERED, RED (section 10: 0 of 9 answers identical): **use at least 2 to 3 repeats** and report the flip rate; if it differs a lot, add `"cache_prompt":false` through `customJson` and time it (plan section 4) |
| Ask time under 8 minutes with the app's default thinking | green. Over 8: **turn thinking off for every arm and say so** (open question 1 of the plan) |
| Judge agrees with the owner on at least 90% of the pilot answers (the owner's labels against the judge's `official` label) | green. Below: **fix the judge setup first** (open the disagreements; the plan's fallback is pre-check plus hand labels) |
| Summary time within about 2x of 1 minute each, so the plan's 50 to 55 hours holds within about 2x | green. Much slower: rewrite plan section 8 with the measured numbers and **ask again before booking nights** |
| Memory: no heavy paging with the owner's model stopped, and the measured resident size fits in 48 GB with room | green. Heavy paging even then: **fix the context or the server flags first** |
| The owner's Margin was never touched and its ports were never used | must be true. Otherwise stop |

The pilot ends with plan section 8 rewritten using these numbers (plan, row S6).

## 9. What is still open

Section 10 answers the rest (the scripted stack ran for real, `build:all` works, `--temp 0` and `--seed` were tested, `snapshot` and `stack --data-dir --keep` ran against the real CLI).

- That the second Qwen4 process shares pages with the owner's own Qwen4 (not measured; the pilot ran with the owner's server stopped).
- Group B (64K) was measured later (section 10 lists the numbers); the memory table in section 3 is still the planning guess, section 10 has the measured peaks.
- The owner's own hand labels of the pilot answers (the judge's agreement with the owner is not known yet).
- Resuming a work folder that was started before this change: `--background-jobs off` is not part of the run's config hash, so do not resume a folder that was started without it.
- That two work folders are byte-comparable: the run id and wall-clock fields differ by design (the plan compares `answer` and `request_hashes`).

## 10. What the 2026-12-23 prep run measured

Pinned Margin commit `41129b56723d04f522834da906abb40e6447c2dc` (detached checkout, `npm ci` and `npm run build:all` clean). Offline suite 474 passed, 11 skipped; gated `LME_E2E_STACK=1 tests/e2e/test_stack.py` 6 passed.

- **Confinement** (`tests/e2e/test_confinement.py`, gated): with the scripted model, `read_file`, `grep_search` and `file_glob_search` on paths outside the chat's folder (an absolute path, the dataset path, `~/...`, a `../` chain, the home folder, `/`) are all refused by margin-cli ("outside the chat's folder needs approvals, which this headless run does not have", or "is the owner's live Margin data") and never reach the model server; a path inside the chat's folder does. The chat and summary servers now run in an empty folder (`servers-<W>/server-cwd`), not in this package.
- **Feed speed**: 16K, question `19b5f2b3` (43 sessions, 486 turns), margin arm, 20 summaries: **15 min 16 s** for the feed, about 45 s per summary (the plan guessed 1 minute). Before `--background-jobs off` was passed to the stack the same feed was on course for about two hours (pin observer: 20 s wait per long user turn).
- **Memory pre-flight**: the ask phase refused every time on this Mac ("need 38.2 GB ... only 16 to 22 GB is free or reclaimable"), because the check counts the whole 33 GB Qwen4 file although it is mapped from disk. Groups A and C ran with `--skip-memcheck` on the ask phase, with the owner's OK, and stayed healthy: chat server resident peak 18.4 to 21.1 GB, swap flat at 14 to 15 GB (it was 13.3 GB before), no `Insufficient Memory` or `Compute error`. Group B (64K) was refused at the same check and was NOT run (no skip authorised; `iogpu.wired_limit_mb` was 40960 so the GPU check was not the blocker).
- **Pilot, groups A and C, two repeats** (3 questions: `19b5f2b3` single-session-user, `1c549ce4` multi-session, `6613b389` temporal-reasoning; judge = the same Qwen4, 9 model-decided verdicts per repeat; the 8 verdicts I hand-checked were all right, the pre-check disagreed once and the judge was the right one):

| Arm / mode / window | r1 correct | r2 correct | feed per question | ask per question | failures |
|---|---|---|---|---|---|
| margin, Mode 1, 16K | 0/3 | 3/3 | 8 to 10 min, 21 to 24 summaries | 72 to 165 s | none (all `complete`, exit 0) |
| floor, Mode 1, 16K | 0/3 | 0/3 | none | 10 to 19 s | none |
| margin, Mode 2, 32K | 3/3 | 3/3 | 8 s (no summaries) | 7 to 19 s | none |

  `prompt_n` never passed the window (largest 10,494 at 16K). Each ask is a few hundred to a few thousand prompt tokens and 60 to 450 generated tokens.
- **Repeats are NOT identical**: 0 of 9 answers equal and 0 of 9 request hashes equal, raw or after normalising the work path (`compare_repeats`). The gemma summaries and the model's own choice to search differ between repeats (r1 margin 16K answered "I don't have that" on two questions after 0 to 5 tool calls; r2 found both). So one repeat is NOT enough: the plan's go/no-go row for "byte-identical repeats" is RED, and the full runs need at least 2 to 3 repeats or a variance estimate. The `--temp 0 --seed` check the runbook marked unverified is answered: it does not make a run repeatable here.
- Judge self-grading: the judge is the same Qwen4 that answered; the owner's hand labels (section 6) are still to do.
