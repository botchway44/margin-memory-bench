# The LongMemEval adapter on margin-cli (C-434, uses C-436)

Status: plan, nothing built. Board lines C-434 (memory benchmark) and C-436 (margin-cli). This plan replaces the design part of `docs/plans/memory-e2e-longmemeval.md`, which assumed a Python harness written before margin-cli existed. Section 1 says what carries over.

Owner, 2026-12-17: "End-to-end LongMemEval through Margin". Feed each question's sessions into Margin's real memory path, let it compact and pin, then ask the question and check whether the right information comes back. "a local model is small and its compactions will definitely be a lot ... after all those compactions are we able to retrieve the right info, because if that works the compactions don't matter"; "it's only slow for a local model but that's fine"; chat model Qwen4; windows "16 and 32 and 64 to see the difference"; Mode 1 (one long chat) and Mode 2 (one chat per session, in one project, found through `search_chats`); `me/` is not tested; "we need determinism". The results will go into a public article.

**Evidence.** I read the code but ran none of it. `cli/` = `ui/apps/margin-cli/src/` on `feature/agent-core-s4-cli` at 8fa9598c. `core/` = `ui/lib/agent-core/src/` and `store/` = `store/src/chatstore/`, both at that same commit. `bench/` = this branch (`feature/retrieval-bench`). LME = github.com/xiaowu0162/LongMemEval at commit 9e0b455f. **[measured]** = I ran it today on the data on disk (scripts in section 10). **[guess]** = an estimate the pilot will replace. **[not verified]** = I could not check it, with the reason.

## 0. Headline

1. **Build a small Python adapter under `store/tests/lme_e2e/`.** It runs margin-cli as a subprocess, gives every question its own throwaway store, and starts and stops its own model servers by PID. It never uses the owner's 8123. Results are per-question JSON lines, so a crashed run can resume.
2. **The compaction count is lower than the earlier plan said, and at 64K little evidence is still live when the question comes** [measured, section 2c]. 16K means about 22 compactions per haystack. 64K means 3, and the third one lands near the end, so only 73 of 500 questions still have any evidence in the live context. At 64K the memory path does the work for about 85% of questions, so 64K is a real test too. A second finding: at 64K the summary input is cut to 24,000 tokens, so about 44% of each folded stretch never reaches the summary model. That text survives only in the notebook and the episodes.
3. **Dates.** Margin puts no dates in the request text, so the adapter adds no `[Session date: ...]` line in the Margin arms (section 2b). Dates reach the model only as message timestamps (through `search_chats` and `notebook_index`) and through `get_datetime` (`--date`). One labelled reference point uses the paper's own dated prompt.
4. **Determinism** comes from fixed server flags, temperature 0 in the request, `TZ=UTC`, a quiet store with no background model jobs, and the pilot proving byte-identical repeats (section 4).
5. **Two small margin-cli additions are needed** (slice S5): a store snapshot, so that one feed serves every arm, and `--workspace` on `ask` and `ingest`. There are workarounds until they land.
6. **Honest power.** With 36 questions, one arm must win by about 6 to 10 questions net (17 to 28 points) before any difference counts. The hybrid search's retrieval-only gain (+1.9 points recall_any@8) is far too small to show up at that size (section 6).

## 1. What changes from the earlier plan

| Earlier plan (`memory-e2e-longmemeval.md`) | Now |
|---|---|
| A Python `World` adapter plus memeval's `compaction.py`, with eight parity gaps D1 to D8 (its section 1) | margin-cli runs the app's own code: `shouldCompact` and `compactBranch` (`cli/compaction.ts:98-104,137-202`), `fitForSummary` with the 24k cap (`:153-156`), and append-or-resummarize at 5,000 tokens (`:148-150`, `core/compaction.ts:262-269`). D1 to D4 and D7 close by construction. D8 (`search_chats` was a stub) becomes a real FTS5 search in Mode 2 |
| Arms A0 to A4 (memory layers switched on one at a time) | No longer separate arms: margin-cli always runs the whole app path. Pins, notes and the episodes are simply on. The layer ablations stay in memeval (C-174) |
| `[Session date]` line in the text | Not in the Margin arms (section 2b). Kept only for the "paper oracle" reference point |
| Compactions 27 / 8 / 3 at 16K / 32K / 64K; "a third of the haystack live at 64K" | 22 / 7 / 3, with the evidence live for 35 / 105 / 73 of 500 questions [measured, section 2c] |
| Qwen3.5-9B for answering and judging | Qwen4-35B-A3B (the owner's model, `run.sh:107`) |
| The searcher seam inside `ToolBox` | A transparent HTTP proxy in front of the throwaway store (section 3) |

What carries over: the dataset loader `bench/store/tests/retbench/longmemeval.py:20-62,151`, the retrieval arms (`retbench/arms.py:42`, `arms_dense.py:101,157`), the llama-server client and the embedding cache (`retbench/llama.py`, `cache.py`), the judge facts, and the decision-rule style.

## 2. Architecture and feeding

### 2a. What the adapter is

`store/tests/lme_e2e/` (Python, standard library only, like retbench) plus the entry script `store/tests/longmemeval_e2e.py`. It is not part of pytest; its offline tests are. Later it can move to its own repo behind one interface:

```python
class MemorySystem(Protocol):
    name: str
    def versions(self) -> dict[str, str]: ...                  # CLI commit, store build, model sha256s, llama-server version
    def run(self, q: BenchQuestion, cfg: RunConfig) -> RunResult: ...
# BenchQuestion: id, type, text, date, sessions[(id, date, turns[(role, content)])]   (no gold, no has_answer: the system never sees them)
# RunConfig:     mode (1|2), window, arm, repeat, seed
# RunResult:     answer, events (the CLI's JSON lines, verbatim), compactions, tool_calls, prompt_n, predicted_n, timings, exit
```

The judge, the scoring and the report sit outside that interface, so another harness can plug into the same scoring.

**Processes, per question** (all on free ports, all stopped by PID in a `finally`, refused if a port is 8123, 8124, 6026 or 8888):

| Process | How | Notes |
|---|---|---|
| Summary model | `llama-server -m gemma-4-E4B-it-Q3_K_S.gguf -c 32768 -np 1 -ngl 99 -fa on --jinja --temp 0 --seed 20261217` | This is the model the app uses (`run.sh:159`), with the store's own on-demand flags (`store/ondemand.py:88`). `--temp`/`--seed` are added because the store's summary request sends no sampling fields (`store/summarize.py:115`). Started once per run and shared, since it holds no state between requests |
| Chat model (Qwen4) | `llama-server -m Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf -c W -np 1 -ngl 99 -fa on --cache-type-k q8_0 --cache-type-v q8_0 -b 2048 -ub 2048 --no-reasoning-preserve --tools read_file,file_glob_search,grep_search --seed 20261217` | The app's flags (`run.sh:347-351`), minus the MTP drafter, the vision file and the host cache, for determinism (the pilot measures whether that matters). One server per window. `--tools` is needed because margin-cli takes those three tool definitions from llama-server (`cli/tools/index.ts:50-55`) |
| Store | `margin-cli stack --summary-url <gemma>`, **no `--model`** | Its own temp data folder and HOME (`cli/stack.ts:99-131`). Without `--model` the store's agent URL is `:9` (`:121-123`), so `ModelGate.is_free` is always false (`store/model_gate.py:109-121`, passed in at `store/server.py:1869`). That keeps notebook page summaries (`store/notebook_routes.py:94-95`), tree-node upgrades (`store/tree_upgrade.py:45-50`) and the pin observer (`store/pin_observer.py:129-135`) off. See 2d |
| Proxy (hybrid arm only) | in-process HTTP proxy, section 3 | |

**One store per question and arm.** In Mode 2, `search_chats` searches the asking chat's whole workspace (`cli/store-client.ts:97-105`). Also, FTS5 bm25 statistics cover the whole table, so other questions' text in the same store would change the ranking (SQLite FTS5 documentation, not re-read today). `stack.stop()` deletes the folder (`cli/stack.ts:140`). The adapter therefore copies out what it keeps first: the run's events go to stdout, and the snapshot comes from S5.

**Environment for every child process:** `TZ=UTC` (the CLI reads `--date` in local time, `cli/run-options.ts:29-36`), a fixed `HOME` per stack (set by stack), and an empty working folder as the current directory. `ask` always gets `--no-cwd`, so the model reaches only its chat's own folder (README "working folders").

### 2b. Dates: the decision and the evidence

- **The app shows no date in the request.** `core/request/` has no date or timestamp in the prompt (grep: only `fold-pins.ts` uses timestamps, for ordering). The CLI says so itself: "get_datetime ... stands in for a date line in the prompt: the app has none" (`cli/tools/index.ts:58`).
- **Where a model can still see dates:** `search_chats` prints each message with its full local ISO date-time (`core/search-chats.ts:322-325,368`) and accepts time ranges. `notebook_index` prints `MM-DD HH:MM` per page, with no year (`store/notebook.py:224`). `get_datetime` returns `--date` (`cli/run-options.ts:39-45`).
- **The paper gives every session a date line** (`### Session N:\nSession Date: ...`) and puts `Current Date:` before the question (LME `src/generation/run_generation.py:55-57,251-253`). It also sorts sessions by date first (`:225`).
- **The data is not in date order:** 211 of 500 haystacks are unsorted, 95 contain two sessions with the same time, and 76 questions are dated before the haystack's last session [measured].

**Decision.**
1. Sessions are fed in date order, with ties broken by dataset order, as the paper sorts them.
2. Each message gets `timestamp = session date + k seconds` (k = position in the session).
3. No date text is added in the Margin arms.
4. The question goes in with `--date <question_date>`; the CLI parses the LongMemEval spelling itself (`cli/run-options.ts:29-31`).

This measures Margin as it is. Mode 1 temporal questions will probably suffer, because summaries are written from undated text. That is a finding to report, not something to patch. To separate "Margin loses dates" from "Margin loses facts", one diagnostic arm "dated-text" (Mode 1, 32K only) prefixes each session's first user turn with `[Session date: <date>]`. It is labelled and never counted in the headline.

### 2c. Mode 1: one chat that keeps compacting

Feed file: `turns.jsonl`, one `{"role","content","timestamp"}` per line, in user/assistant pairs (`cli/ingest.ts:24-64`). A user turn with no assistant reply gets an empty assistant line, logged in the trace. Command: `ingest --store S --conv <qid>-m1 --file turns.jsonl --window W --threshold 0.7`. Then `ask --store S --model Q --conv <qid>-m1 --question <text> --date <qdate> --window W --threshold 0.7 --no-cwd --settings bench-settings.json --dump-requests <dir>`.

What `ingest` does on each turn (`cli/ingest.ts:113-136`):
- It runs the app's compaction check before the user turn.
- It writes the pin delta into the user message.
- It saves both messages.
- It runs the after-reply hooks (`cli/hooks.ts:12-45`): notebook sync (`/api/notebook/sync`), page summaries (skipped here, see 2d), and `POST /api/pins/observe`, which applies the store's code rules to the person's latest message (the rules are listed in the earlier plan, section 2).

`ingest` is a path the app never takes, and every event says `"feed":"ingest"` (`cli/cli.ts:156`). The report says so too.

At question time `ask` runs one more compaction check (`cli/ask.ts:110-115`). `search_chats` exists in Mode 1 too: with `include_current` it searches this chat's raw, uncompacted messages (`core/search-chats.ts:554`). That is a real third retrieval path, so the trace records which tool returned the evidence.

**Compactions [measured with the app's rule]** over all 500 S haystacks. Haystacks are 130k to 147k tokens (median 140k) by chars/3.5. The rule: compact when the estimate is above 0.7 × W; keep at most 5 steps and 3,000 tokens; notes are appended until they pass 5,000 tokens and are re-summarized after that. Summary size is the one input I had to guess, so I ran 500, 1,000 and 2,000 tokens:

| W | Compactions per haystack (median, range) | Re-summaries (lossy) | Evidence still live at the question | Summary input (median) | Share of each stretch cut before summarizing |
|---|---|---|---|---|---|
| 16K | 22 (19-25); 20 to 25 across summary sizes | 3 (1 to 8) | 35 / 500 (31-35) | 7.0k tokens | 0 (only re-summaries are cut, at most 50%) |
| 32K | 7 (7-8) | 1 (0 to 2) | 105 / 500 (52-105) | 18.7k | ~0 |
| 64K | 3 (2-3) | 0 | 73 / 500 (69-102) | 42.7k | **44%** (min(0.75 × W, 24,000) cuts the middle out, `cli/compaction.ts:154-156`) |

The simulation leaves out a few things: the system message, the tools, the default principles and the notes are not in the estimate. A fresh store has no `me/` or workspace notes, which leaves only the small cwd note.

**Time.** Measured on 2026-12-09: 36 gemma summaries of up to about 11k tokens took about 36 minutes (`docs/evals/memory-baseline-2026-12-09-long.md:17,151`), so about 1 minute per summary [measured, another workload]. Everything below is a guess:

| | Feed per question | Ask per question per arm (Qwen4; prompt speed at 45k never measured) |
|---|---|---|
| 16K | 22 × ~40 s ≈ 15 min, plus ~3 min of store calls for 490 turns | ~2 min |
| 32K | 7 × ~1 min ≈ 7 min, plus 3 | ~3 min |
| 64K | 3 × ~2 min ≈ 6 min, plus 3 | ~4 min, more with thinking on |

### 2d. Background model work is off, and why

In the app, page summaries, tree-node upgrades and the pin observer run only while the chat model is idle, and their timing decides whether they finish before the next turn. With `--model` pointing at Qwen4, the store would start them whenever `/slots` reads free. Whether a page summary or a model-written tree node exists when the question comes would then depend on speed, which breaks determinism. About 490 notebook calls of up to 3 pages each would also add hours [guess].

So the main runs use a quiet store. What the model has at question time:
- the code-made tree nodes, which are written at episode save (`store/episode_routes.py:94`; the model pass upgrades them later, `store/tree_upgrade.py:1-3`);
- page text with no page summaries;
- pins from the code rules only.

Every report states this difference. **Not verified:** whether page summaries are indexed for `notebook_search`. They appear in `index.md` (`store/notebook.py:227-229`). Slice S1 checks this with one test.

### 2e. Mode 2: one chat per session, one project

There is a gap: `seed` can put a chat in a project, but `seed` runs no hooks and makes no chat folder (`cli/seed.ts:72-95`, `cli/chat-writer.ts:35-44`). `ask` and `ingest` make a new chat with `start()` but pass no workspace (`cli/ask.ts:96`, `cli/ingest.ts:106`).

- **Workaround (works today):** seed every session chat and the question chat empty, with `"workspace":"lme-<qid>"` and `createdAt` = the session date. Then run `ingest --conv <qid>-sNN` per session, which goes through the hooks because the chat already exists (`cli/ingest.ts:98-107`). Then `ask --conv <qid>-q`. What this misses compared with the app: those chats have no "Set working directory" note (`cli/chat-writer.ts:60`).
- **Fix (slice S5):** `--workspace NAME` on `ask` and `ingest`, passed to `start()`.

Sessions are about 3k tokens each (median 2,977, p95 5,215, largest 22,320). Only 4 of 23,867 sessions pass 0.7 × 16K, so Mode 2 almost never compacts [measured]. **In Mode 2 the window changes only how much of a `search_chats` reply fits.** It is cheap (no summaries), so all three windows are run, but expect small differences between them.

## 3. Arms, reference points and the retrieval seam

| Arm | What the model gets | Tells us |
|---|---|---|
| **Floor** | One chat seeded with the newest turns whose estimate is at most 0.6 × W, so `ask` does not compact. `--no-search-chats`. The notebook rebuilt from that chat holds only what is already in the window (`store/notebook_routes.py:49`) | what the window alone gives |
| **Oracle (Margin)** | Only the evidence sessions (`answer_session_ids`, text taken from the S file), seeded into one chat and asked the same way, at 64K | the ceiling for this model and date policy in Margin's request shape |
| **Oracle (paper)** | A direct llama-server call: the paper's reader prompt with the evidence sessions, `Session Date` lines and `Current Date` (LME `run_generation.py:57,251`). No Margin | anchors our numbers to the paper's protocol; labelled as outside Margin |
| **Margin-FTS5** | Mode 1 or Mode 2 as fed above; v1 tools | Margin as it is |
| **Margin-hybrid** | The same store, with ranked searches answered by FTS5 + bge-small, RRF k = 60 (the winner on retrieval only: `docs/evals/retrieval-compare-2026-12-17/README.md`, recall_all +6.2 points) | whether the retrieval gain survives end to end |
| Dated-text (diagnostic) | Mode 1 at 32K with the date line | how much is lost because of dates |

**Tool policy for every arm (recorded per arm in `run.json` `config.ask_tools`; `--chat-tools` sets the llama-server file tools, default these three read-only ones; a write or shell tool refuses the run):** v1 only (`cli/cli.ts:70`). That means the file tools inside the chat folder, the notebook tools, `output_read`, `search_chats` and `get_datetime`. Web, shell, sandbox, browser, board, tasks and schedule are refused and never offered (README "Tools"). No `--tools files-write`, and always `--no-cwd`.

**The retrieval seam.** Only two calls rank anything:
- `notebook_search`: `GET /api/notebook?what=search` → `Notebook.search` → FTS5 (`store/notebook.py:247-268`; the route also returns the episode hits, `store/notebook_routes.py:54-58`);
- `search_chats`: `GET /api/search/messages` (`cli/tools/search-chats.ts:59-69`, `store/server.py:1005-1029`).

The hybrid arm puts a transparent proxy between margin-cli and the throwaway store, so `--store` points at the proxy. The proxy forwards every byte, except those two responses:
- For `found` it re-ranks the conversation's notebook pages, read from the stack's data folder or through `what=page`, with `retbench` `HybridArm` (`retbench/arms_dense.py:157-172`), and returns the same `{page, score, snippet}` shape. `episodes` passes through.
- For `items` it re-ranks the message hits in the same way.

The proxy changes no product code, the CLI's defaults stay untouched, and it exists only for the throwaway store. **R0 pass-through proof:** with re-ranking off, the proxy must return byte-identical bodies, and the `--dump-requests` hashes must match a direct run. The real product change (a vector table and background embedding) is a separate later plan: `memory-search-compare.md` slice 5. Embeddings run on CPU (`-ngl 0`), cached by (model, sha256).

## 4. Subset, determinism, resume, results

**Subset:** 6 per type × 6 types = 36, drawn with `random.Random(20261217)` per type from the sorted ids of the S file. Abstention questions (30 of 500, spread across types [measured]) stay at their natural share. The ids are committed in `store/tests/lme_e2e/fixtures/subset-36.txt`.

A secondary subset is reported separately and labelled as selected, not representative: the 28 questions where hybrid and FTS5 disagreed on recall_all in the retrieval-only run (27 wins, 1 loss, retrieval-compare README). It tests whether those retrieval wins show up in the answers.

**Determinism.**

| Source of variation | Fix | Still not deterministic |
|---|---|---|
| Sampling | `bench-settings.json` = `{"temperature":0, "customJson":"{\"seed\":20261217}"}` through `--settings`. Both keys reach the body (`core/request/options.ts:96-109`, `body.ts:128`), so the dump records them. The summary server uses its CLI flags | **[not verified]** that llama-server applies `--temp`/`--seed` to requests that send none. The pilot checks it with byte-identical repeats |
| Batch and cache numerics | `-np 1`, fixed `-b/-ub`, no drafter, `--cache-ram 0`. `cache_prompt` stays as the app sends it | llama.cpp documents that a reused prompt cache can change logits on some backends [from memory of the server README, not re-read]. If the pilot shows any difference, the answer stage adds `"cache_prompt":false` through customJson and records the time cost |
| Clock and timezone | `TZ=UTC`, `--date`, timestamps from the dataset | wall-clock fields in events (kept, but not compared) |
| Background jobs | quiet store (2d) | none known |
| Thinking | `--settings` cannot set the effort today (`cli/real-builder.ts:45`, default sends nothing, `core/request/options.ts:78`) | Qwen4's template decides: open question 1 |

**Repeats:** the pilot runs every condition twice. If every answer is byte-identical, the full runs use 1 repeat. Otherwise they use 2, analysis uses repeat 1 (decided now), and the report gives the flip rate. **Owner, 2026-12-18: repeat 2 runs the questions in REVERSE order** (`--order reverse`, recorded as `order` in `run.json`), so a drift that depends on the order in which the machine warms up cannot hide as "identical". `--order reverse` reverses the arms too (hybrid before margin), recorded as `arm_order` in `run.json`. `compare_repeats` prints both question orders and both arm orders, and says when they are the same. The model reads the work folder's path in the fed store's chat text, so a byte-identical repeat needs the SAME neutral path (`run.py` refuses a path with margin, bench, lme, pilot, longmemeval, oracle, floor or hybrid in it); `compare_repeats` also reports the request hashes after the work path is normalised.

**Feed, then ask (owner, 2026-12-18: "feed with gemma, then ask with Qwen4").** Each window runs in two phases and the two models are never on the GPU together:

1. FEED: only the summary model runs. For every (question, mode, window, feed group) that needs history, `margin-cli stack --data-dir <work>/stores/<id> --keep` is started, the chats are seeded and ingested, and the store is stopped. `stores/<id>.fed.json` marks it done (commands, compactions, timings, and the sha256 of the fed folder), so a crash between the phases resumes at the ask phase with no refeeding.
2. ASK: the chat model runs, and the summary model runs on the CPU (`-ngl 0`) for the rare compaction at question time. For each arm, `margin-cli snapshot` copies the fed store (it refuses a live store), the copy is hashed (`snapshot_sha256` in the result), a stack runs on the copy and `ask` runs there. The fed store is never touched, and the copy is removed afterwards.

`--phase feed|ask|both` (default both) lets the pilot run in two sittings. Before each phase a memory pre-flight checks that phase's model set. **Shared feed:** the `margin` and `hybrid` arms of one (question, mode, window) ask copies of the SAME fed store (feed group `memory`), so a difference in summary wording cannot leak into the retrieval comparison; the feed runs once, not once per arm. `floor` and `oracle` feed different content and keep their own stores. `--background-jobs on` is refused: the store's jobs need the chat model during the feed. Chat and project names are neutral (`c-<sha1(question id, group)[:8]>`), because the store writes the folder it was fed in into the chat text the model reads: no question-id suffix (`_abs`) and no arm name may appear there.

**Ended early is not a failure:** an `ask` whose `run_end` exit is `turn_limit`, `loop` or `stalled` is a recorded model outcome. Its result is written as printed (the text may be empty), with `exit` set to that word, `ended_early: true` and `answer_final` (the CLI's `final` flag on the answer event, null when absent); it is NOT retried and NOT dropped from the other arms, the judge is given an EMPTY response for it when `answer_final` is not true (so it is almost always wrong (a judge-model yes is flagged for hand review); the printed text stays in the result file), and the analysis counts these per (arm, mode, window) cell (T1 block `Ended early`). A failed ask still never becomes an empty 'no': an infrastructure failure keeps the rule below.

**Failures:** a question whose `ask` exits with anything but 0 or 5 (without such a `run_end`), prints no `answer` event, times out, or whose feed fails, is RETRIED ONCE in the same run (the retry is recorded in `retries` in the result). If it fails again, `failed/<same relative path>.json` is written (exit code, stderr tail, timestamp, one line per attempt), no result file is written, and the question is DROPPED from every arm of that (window, mode) cell only (owner decision: a question that fails at 16K is still tried at 32K and 64K). The run goes on with the next question. A resume skips dropped questions; `--retry-failed` runs them again. The headline tables use one common question set (questions judged in every arm); `failures.md` lists the questions left out and why, and with T1 shows the share each arm dropped; a loud WARNING line appears when two arms' drop counts in one cell differ by 3 or more (a failure caused by the system under test must not hide behind the common set). A judge reply that is unusable (HTTP error, empty, neither yes nor no) is a verdict with `path: "error"`: counted and left out, never "no".

**Resume:** every (mode, window, arm, question, repeat) writes `results/<mode>/<W>/<arm>/<qid>.r<k>.json` atomically (temp file, then rename) when its answer is done. The judge writes `judged/...` beside it. A restart skips existing files. `run.json` holds the configuration hash, and a resume under a different hash is refused.

**Result line (one JSON object per answer):** `run_id, run_start (ISO), config_hash, qid, qtype, abstention, mode, window, arm, repeat, answer, exit, cli_exit_code, tool_calls[{name, args, chars, isError, refused}], evidence_tool (the first tool whose result contained a gold session's text), compactions[{kind, tokensBefore, tokensAfter, summaryChars, episode}], compaction_failed, pins{added, moved}, prompt_n, predicted_n, request_hashes[], ms{feed, ask, judge}, evidence_live_at_question (computed offline from the fed turns and the compaction events), versions{margin_cli_commit, cli, agentCore, node, store_build, llama_server, gguf_sha256{qwen4, gemma, bge}, lme_commit 9e0b455f, data_sha256}`.

A run whose CLI exits with code 5 (a compaction failed) is kept and flagged, never silently retried.

**Committed:** code, the subset ids, the vendored judge prompts, and `docs/evals/longmemeval-e2e-<date>/`: the method, checksums, per-question results (answers plus labels: LongMemEval is MIT), tables, and the owner's hand labels.

**Outside git** (a neutral work folder such as `~/w/a`, never a path with the benchmark's name): raw event logs, request dumps, store snapshots and the embedding cache. Data stays in `~/margin-bench-data/`.

## 5. Judge

**Prompts:** vendored word for word from LME `src/evaluation/evaluate_qa.py:24-43` at 9e0b455f (MIT, credited), and pinned by sha256 in a test. There is one prompt per type:
- single-session-user/assistant and multi-session: "answer yes if the response contains the correct answer ... If the response only contains a subset ..., answer no";
- temporal-reasoning: the same, plus "do not penalize off-by-one errors for the number of days";
- knowledge-update: earlier information alongside the updated answer is acceptable;
- single-session-preference: the answer is a rubric, and "The model does not need to reflect all the points";
- abstention (`_abs` in the id): yes if the response "correctly identifies the question as unanswerable".

Official settings: one user message, `temperature 0`, `max_tokens 10`, label = `'yes' in reply.lower()` (`:102-113`). We log that label and a strict one (the reply starts with "yes").

**The judge is the same Qwen4 GGUF, run in a separate stage after all answers.** It is a fresh server process (`-c 8192 -np 1 --temp 0 --seed`), with `chat_template_kwargs: {"enable_thinking": false}` in each request, because a thinking model would spend the 10 tokens thinking. The judge sees only the question, the gold answer and the response, never Margin's context or the answerer's server state. That separation is all "not contaminated" can mean here. The self-preference risk remains (the same weights may favour their own phrasing), and the hand check covers it.

**Deterministic pre-check:** when the gold answer is a number, a date or at most 4 words, both texts are normalised (case, punctuation, number words, date forms) and containment is tested. For abstention a fixed regex looks for "not mentioned / no information / I don't know". A pre-check hit that the judge marks "no", or the reverse, goes on the hand list. A pre-check miss decides nothing, since paraphrases are legal.

**Hand validation:**
1. The owner labels every pilot answer.
2. He then labels a seeded stratified sample of 40 answers from the full run (balanced by type and arm), blind: no arm, no judge label.
3. The judge's numbers are used only if agreement is at least 90% (36 of 40). Cohen's kappa is reported as well.
4. Below that, the headline uses the pre-check plus hand labels on the disputed items, and the report says so.

**Known risks:** leniency on partial answers; position and verbosity bias; abstention ("I don't see that" vs a wrong guess); the subjective preference rubric; the "yes" substring ("not yes" counts as a pass, hence the strict label); long answers. Our numbers are compared between arms only, never with the paper's GPT-4o table.

## 6. Analysis: the rule, fixed before any run

- **Unit:** paired per question, the same 36 questions in every arm and window.
- **"X beats Y"** only if the exact two-sided McNemar test on the discordant pairs gives p < 0.05, with Holm correction across the primary comparisons. Then the result is reported with its net count and the 95% paired-bootstrap interval of the accuracy difference (10,000 resamples, seed 20261217).
- **Primary comparisons:** (P1) Margin-FTS5 vs floor, Mode 1, at 16K, 32K and 64K; (P2) Mode 2 vs Mode 1 at 32K; (P3) Margin-hybrid vs Margin-FTS5, Mode 1 at 64K. Everything else is descriptive.
- **Headline:** recovery = (Margin − floor) / (oracle(Margin) − floor) per window and mode, with its bootstrap interval. It is split by "evidence live at the question" vs "all evidence folded", because the live share is the window's credit, not the memory's.
- **Power [computed]:** exact McNemar needs 6/0 with 6 discordant pairs, 9/1 with 10, 12/3 with 15 and 15/5 with 20. So a net 6 to 10 questions of 36, which is **17 to 28 points**. Hybrid vs FTS5 will almost certainly show "no difference shown" on the main subset, and the secondary subset is where to look.
- **Tables for the article:**
  - (T1) accuracy, by arm × window, Mode 1 and Mode 2, with n;
  - (T2) recovery per window;
  - (T3) per-type accuracy (6 rows) for floor, FTS5 and oracle;
  - (T4) folded vs live;
  - (T5) tool use: share of questions that searched, the evidence tool, searches per question;
  - (T6) cost: minutes per question per stage, compactions, summary failures;
  - (T7) judge agreement.
  
  Every arm is reported, including the ones that lose.

## 7. Slices

All slices are benchmark code (LOW) except S5 (a CLI change on the test path, also LOW, but in the C-436 package). Tests use **scripted model servers only**: a Python fake llama-server that serves `/health`, `/props`, `/slots`, `/tools` (the three definitions), `/v1/chat/completions` (canned summaries, or a per-question script of tool calls and then an answer) and `/embedding`, as `bench/store/tests/memeval/scripted.py` does. No real model runs in any test. CI runs the unit layer. The scripted-stack e2e needs `uv`, `node` and a built margin-cli (`MARGIN_CLI=<dist/bin.js>`), and it fails, not skips, when selected without them.

| # | Slice | Done when (deterministic, offline) | Owner's go |
|---|---|---|---|
| S1 | Skeleton: loader → feed files (Mode 1 and 2, dates, ties), process manager (free ports, live-port refusal, PID shutdown), margin-cli runner (JSON lines), result writer and resume; **1-question dry run** on `retbench/fixtures/lme_tiny.json` with scripted servers | Feed files byte-equal hand-written goldens; the compaction events equal hand-computed counts at W = 2048 and 4096; a killed run resumes and skips the finished file; every child PID is gone afterwards; no connection to 8123/8124/6026/8888 (a guard test); the page-summary indexing question in 2d is answered by a test | no |
| S2 | Judge: vendored prompts (sha256), pre-check, the official and strict labels, blind hand-label export and import, agreement and kappa | A scripted judge gives hand-checked labels on 8 fake answers; pre-check cases (number words, dates, abstention) pass; prompts are byte-equal to LME at 9e0b455f | no |
| S3 | Floor, oracle (Margin and paper), the subset file, analysis and report (McNemar exact, Holm, bootstrap, recovery, T1 to T7) | Fixed fake results give hand-checked p-values and recovery; the subset draw is reproducible | no |
| S4 | Hybrid proxy arm | Pass-through gives byte-identical bodies and equal request hashes; a fake embedder gives an exact hand-checked order for both routes; `index` runs once per conversation | no |
| S5 | margin-cli: `stack --data-dir/--keep` (snapshot after feed, then start each arm on a copy) and `--workspace` on `ask`/`ingest` | Two stacks started from one snapshot give equal `/api/conversations` and notebook state; a new chat made by `ask --workspace X` lands in project X with its cwd note; the parity test stays green | no; coordinate with B5 |
| S6 | Pilot: 3 questions (single-session-user, multi-session, temporal, drawn from the 36). Mode 1 at 16K and 64K, plus Mode 2 at 32K. Floor, FTS5 and oracle, plus hybrid on one window. Everything twice | Measured: minutes per summary and per ask, the server memory high-water mark, `prompt_n` vs the CLI estimate (does 16K overflow?), byte-identity of repeats, judge agreement on every pilot answer. This plan's section 8 is then rewritten with the numbers | **yes** (GPU, about 2 to 4 h [guess]) |
| S7 | Full runs, night by night (64K Mode 1 first), then `docs/evals/longmemeval-e2e-<date>/` | The report answers P1 to P3 by section 6's rule | **yes**, per night |

**Order:** S1, then S2 and S3 (one builder each, within the two-builder limit), then S4. S5 can run in parallel in the CLI package once B5 allows. Then S6, then S7. Without S5 the feed runs once per arm, which costs twice the feed time.

**B5 (the shared tool layer, `agent-core-cli-tools.md` W0/W1, still being built).** The adapter talks to margin-cli only through flags, exit codes and JSON-line events, and the proxy talks only to the store's HTTP routes. W1 moves the tool executors but keeps the routes and the events (that plan, section 3a). So S1 to S4 and S6 do not depend on B5. S5 touches the same package and must be sequenced after W1, or kept to `stack.ts`, `cli.ts` and `seed.ts`. The study pins one margin-cli commit for all runs. If B5 lands mid-study, the pilot is rerun before results are mixed.

## 8. Cost and machine

Measured today:
- The Mac has 48 GB and 18 cores. `iogpu.wired_limit_mb` is 0 (the default). The system is already paging: 24% memory free and 3.47M pageouts since boot (`memory_pressure`).
- The owner's Qwen4 is loaded on 8123 (pid 74327) with **12.7 GB resident**.
- **The Qwen4 file is 32.9 GB** (3 shards). The "about 12 GB" figure is resident memory, not the model size. The memory model of the A3B mixture-of-experts on Metal is mmap-backed, so a second server mapping the same file may share those pages [not verified: the pilot reads both RSS figures and the pageout delta].

| Item | 16K | 32K | 64K |
|---|---|---|---|
| Qwen4 growing KV cache (10 of 40 layers keep one, 11 to 21 KB/token at q8_0, `run.sh:162-166`) | 0.2-0.3 GB | 0.4-0.7 GB | 0.7-1.3 GB |
| Qwen4 total (weights shared or not, plus about 1-2 GB of buffers [guess]) | 2-3 GB extra if shared; ~35 GB if not | same, +0.4 | same, +1 |
| gemma summary server at `-c 32768` (3.9 GB file, plus 0.5-0.9 GB KV, earlier plan section 4) | ~5 GB | ~5 GB | ~5 GB |
| bge-small on CPU | <0.2 GB | | |

**Recommendation:** run at night with **Margin's own model stopped** (owner's go). If the pages turn out to be shared, the memory might fit, but there is one GPU: the owner's chats would slow the run and the run would slow the owner. The pilot runs first with his model still loaded, to measure.

**In parallel:** CPU embedding next to anything. Feeding question k+1 (gemma) while asking question k (Qwen4) is possible because the outputs do not depend on timing in a quiet store, but both share the GPU. The pilot measures the gain before this is turned on.

**Total time for 36 questions [guess, to be replaced by S6], with S5's snapshot:**

| | Feed (once per window) | Asks: FTS5 + hybrid | Floor | Total per window |
|---|---|---|---|---|
| Mode 1, 16K | ~11 h | ~2.4 h | ~1 h | **~14 h** |
| Mode 1, 32K | ~6 h | ~3.6 h | ~1.5 h | **~11 h** |
| Mode 1, 64K | ~5.5 h | ~4.8 h | ~2 h | **~12 h** |
| Mode 2 (each window) | ~0.5 h (no summaries) | ~3 to 5 h | shared with Mode 1 | **~4-6 h** |
| Oracle (Margin + paper), once | | ~2.5 h | | |

That is about 50 to 55 hours in total, so 5 to 6 nights. With thinking on, asks could take 2 to 3 times as long.

## 9. Open questions for the owner

1. **Thinking for the answerer:** Qwen4's template default (what the app sends when the effort is "default"), or off? *Recommended:* the app's default for the headline, since this is Margin as it is. If the pilot shows more than 8 minutes per ask, use off for every arm and say so.
2. **Background model jobs off** (no page summaries, tree nodes stay code-made, no pin observer) for determinism, labelled as a difference from the app? *Recommended:* yes. One later night could run 64K Mode 1 with them on, as a labelled comparison.
3. **Stop Margin's Qwen4 during the night runs?** *Recommended:* yes, after the pilot has measured both ways. I restart nothing of yours: you stop it and start it again.
4. **No date text in the Margin arms**, with the "dated-text" diagnostic and the paper oracle as references? *Recommended:* yes. This is honest about Margin today, and the diagnostic shows the cost.
5. **The S5 changes to margin-cli** (a snapshot, plus `--workspace` on ask/ingest)? *Recommended:* yes. Without them each arm repeats the feed (about 2× the time), and Mode 2 runs on the empty-seed workaround.

## 10. How the measured numbers were made

Scratch scripts outside the repo: `/tmp/c434-sim/sim.py`, `sess.py`, `dates.py`, run with `python3 -I` over `~/margin-bench-data/longmemeval/longmemeval_s_cleaned.json` (sha256 `d6f21ea9...`). They use the retbench streaming loader and the constants in `core/constants/compaction.ts:9-48` (threshold 0.7, 3.5 chars/token, 5 steps, 3,000 tokens, notes limit 5,000). Slice S1 brings the simulation into the repo as a tested function, so these numbers can be checked against real `ingest` events in the pilot. The judge script and the reader script were fetched raw from LME at commit 9e0b455f on 2026-12-17.
