# Memory search: compare FTS5 with hybrid search and reranking (C-434)

Status: plan, nothing built. Board line C-434. Related: C-174 (A3 never run), C-163 (public benchmarks), C-214 (arm W), C-113 (take pressure off the GPU), C-318 and C-12 (summary-tree data and summary model, not changed here).

Owner, 2026-12-17: "we need to run a benchmark against this harness and many other harness. I want to understand the retrieval part, if we need to improve it or let it stay the same"; "we havent run the benchmark for the summary tree"; "I am thinking we try hybrid search and reranking since we already have this SQLite FTS5 but I wanted us to compare the benchmark results of both searches. I know it will take time."

## 0. Headline

**Keep FTS5 for now. Measure before building anything.** Today's numbers show recall is lost at compaction, and because the model almost never searches. They do not show the search returning the wrong page. FTS5 has never been measured on its own, though. So the order is:

1. Run the summary-tree arm A3 (one night run).
2. Add a cheap retrieval-only benchmark that needs no chat model.
3. Compare FTS5 with dense, hybrid and reranked search on that benchmark, against a bar fixed before the run.

Hybrid search goes into the product only if it clears the bar. If it does not, we keep FTS5 and record the numbers.

## 1. Where retrieval happens today

| What the model can reach | How | Index | File:line |
|---|---|---|---|
| Other chats (`search_chats`, scoped to the asking chat's workspace) | the UI calls `GET /api/search/messages?scope=` | `docs_fts` in `chats.db`: SQLite FTS5, `porter unicode61`, bm25. Words typed by the person weigh 3x. Kept up to date by triggers. Holds user and assistant text only: no tool output, no tool arguments, no synthetic messages. Each message is capped at 20,000 characters. | `store/src/chatstore/fts.py:30-38,114,158-191`; `fts_chats.py:17-54`; `ui/apps/chat/src/lib/services/search-chats.service.ts:115-123` |
| This chat's notebook (`notebook_search`, top 8) | `GET /api/notebook?what=search` | `index/notebook.sqlite`: FTS5 with two columns, `mine` (the person, weight 3) and `other` (answers, reasoning, tool calls, public tool results; private ones already redacted). ANDs the words, falls back to OR, then falls back to a plain substring scan. | `fts_files.py:17,32,65-83`; `notebook.py:67,169-174,247-268` |
| This chat's compaction transcripts | returned in the same `notebook_search` reply | `index/episodes.sqlite`: the same FileIndex. Indexes the first 60,000 characters of each transcript plus its summary, all in the `other` column, so the 3x weight on the person's words does not apply. | `episodes.py:104-143`; `notebook_routes.py:55-58`; `limits.py:30` |
| Summary-tree notes (`node-NN.md`, `group-NN.md`) | **not searched**. A manifest of at most 24 lines goes in the prompt, and the model opens one note with `read_file`. Budget: 2 notes and 1 exact-words lookup per question. | none | `memory_tree.py:1-17`; `tree_render.py:24-31`; `limits.py:48` |
| Transcripts, word for word | `grep_search` / `read_file` on the episodes folder (regex, no ranking) | none | `tree_render.py:29` |
| Notes in `me/`, workspace and chat (`rules.md`, `progress.md`, `notes.md`), and pins | **not searched**: loaded whole into the system message, up to 12% of the window | none | `memory.py:1-15`; `limits.py:10` |

No model runs in any of these searches: no embeddings, no reranker. `notebook_rank.py:1-4` says so, and `docs/plans/gpu-offload.md:82,159` records "SQLite FTS5 first, no embeddings". That plan explicitly left room for "a tiny CPU embedding model … only if FTS recall is measured as poor". It also names the one miss on its synthetic set: a vocabulary mismatch. "supplier" was asked, "supplies" was written, and porter does not stem them alike.

Stale copy to fix in slice 2: `gpu-offload.md:157` says the file index is `search.sqlite`, but the code uses `notebook.sqlite` and `episodes.sqlite`.

## 2. What is measured today, and is FTS5 the bottleneck?

Measured: the end-to-end harness (`store/tests/memory_eval.py`, `store/tests/memeval/`) with arms A0, A1 and A2 on the long chat. Setup: 3 seeds x 3 repeats, Qwen3.5-9B, 16k window, scored by code (`memeval/scoring.py:41-52`). Report: `docs/evals/memory-baseline-2026-12-09-long.md`.

| Fact from the report | Line(s) | What it says about search |
|---|---|---|
| A0 49%, A1 (facts pinned) 88%, A2 55% | 7 | When the fact is in front of the model, it answers. The gap is about getting the fact back. |
| "The median tool calls is 0 for nearly every question: the notebook and file tools are rarely used" | 95 | The model **does not search**, so ranking quality cannot be the main loss. |
| grep_search 178 calls, read_file 40, notebook_search 34, over 837 A0 answers | 95 | FTS5 (notebook_search) ran on about 4% of questions. |
| Tool facts mostly **wrong** (a look-alike code from the filler), not unknown | 95 | The model answers from a lossy summary instead of looking. Dense vectors are known to be *weaker* than words on exact codes such as `E-4471` (to be confirmed by our own exact-token subset, section 3). |
| A3 "in the harness … but was not run on this chat" | 22, 135, 158 | No summary-tree number yet (C-174). |

Not measured at all:

- Whether a search, when it does run, returns the page that holds the answer (recall@k). Traces keep tool names but not results (`memeval/report.py:19`).
- `search_chats` in the harness is a substring stub over one fake chat, not FTS5 (`memeval/tools.py:96-99`, `runner.py:117`).
- Any public dataset (C-163: nothing in code).

**Honest answer: there is no evidence that FTS5 is the bottleneck.** The measured losses come from compaction (facts left out of the summary) and from the model not choosing to search. A better search can only help on the roughly 4% of questions where the model searches, unless the summary tree, or a later change, makes it search more. That is why the retrieval-only benchmark below is the right instrument. The end-to-end harness cannot see a retrieval change.

## 3. Experiment design, in order

### 3a. A3 baseline on the long harness (C-174)

- Command shape: as in the baseline report, with `--window 16384 --arms A0,A2,A3`, 3 seeds (20261209 to 20261211) x 3 repeats, Qwen3.5-9B Q4_K_M, thinking off.
- A0 and A2 are rerun on today's `main` so that each arm is compared within the same run, on the same code.
- The saved 2026-12-09 summaries are **copied** into the new work folder, which pins stage 1. `runner.stage1` reuses them (`runner.py:35-40`). Only the nodes are written: the small model makes 36 node calls (`runner.py:62-94`). `world_long.py` has had only a lint change since then (`git log`: bc0c413a), so the worlds are the same.
- Small harness change first (slice 1): each search trace records whether its result contained the gold message (`search_hit`). That gives a per-call hit rate for FTS5 inside the real loop.
- Report: per-arm medians with the min-max spread, and paired per-run differences A3 minus A2. Judged against the +20-point bar already set in memory-v2 for A3.

### 3b. Retrieval-only benchmark (no chat model)

A new measurement script (`store/tests/retrieval_eval.py` plus `store/tests/retbench/`), not part of pytest, with an offline test on a tiny invented fixture. Each question has a corpus (the documents of one chat), a query, and the gold document id(s). An arm returns a ranked list, and we score it:

- **Primary: recall@8** (share of questions with a gold document in the top 8). Eight is what `notebook_search` and episode search return (`notebook_rank.py:20`, `episodes.py:132`).
- **Secondary:** MRR@8 and recall@20 (the candidate pool for a reranker).
- Also: query latency p50 and p95, and indexing time per document, on CPU.

Data sets:

| Set | What | Licence | Size | Gold | Use |
|---|---|---|---|---|---|
| LongMemEval-S (cleaned) | 500 questions, each with a haystack of about 50 chat sessions | MIT (dataset card) | `longmemeval_s_cleaned.json` 277 MB; oracle 15 MB; M split 2.74 GB, not needed (HF file list, 2026-12-17) | `answer_session_ids` and per-turn `has_answer` | **primary public set.** Corpus = the question's own haystack, so it is per chat like the notebook. Abstention questions (no gold) are left out of recall. |
| LoCoMo (`locomo10.json`) | 10 long conversations with QA and `evidence` dialog ids | **CC BY-NC 4.0** (`LICENSE.txt`) | 2.8 MB | evidence dialog ids | secondary. Aggregate numbers only, never redistributed (owner question 1). |
| Our planted set | the `world_long.py` worlds for the 3 seeds, indexed as notebook pages and episode transcripts exactly as the store makes them. Queries are the item questions plus one hand-written paraphrase each (e.g. "supplier" vs "supplies"), fixed in the repo. | ours | small, generated | the message that states the final value | covers our real document shape, distractors with look-alike values, and an **exact-token subset** (codes, file names, numbers) |

Datasets are downloaded outside the repo and never committed, and are credited in `THIRD_PARTY_NOTICES.md` when used (memory-v2 section 12.2). Only the invented fixture lives in the repo.

LongMemEval cost control: embedding about 115k tokens per question for 500 questions is too much for one CPU night. Slice 3 first measures CPU throughput on 1,000 turns. The plan then **pins a subset**: 120 questions, stratified by question type, chosen with seed 20261217, with the ids written to a committed file. The subset is sized so that the embedding finishes in under 4 hours. Embeddings are cached on disk by (model, sha256 of text), so every later arm and repeat reuses them, and identical haystack sessions are embedded once.

### 3c. Arms

| Arm | What | Notes |
|---|---|---|
| R0 | **today**: the exact FTS5 code path (`FileIndex.search` for pages and episodes, `fts.search` for messages): AND then OR fallback, bm25, the person's words 3x | called through the real store functions, not a re-implementation |
| R1 | dense only: embed the query, cosine top-k over chunks (one chunk at most 256 tokens with a 32-token overlap; a document scores its best chunk) | |
| R2 | hybrid: reciprocal rank fusion of R0 top-50 and R1 top-50, `k = 60`, equal weights | `k` and the weights are fixed in advance. Tuning, if wanted, uses a held-out dev split of LongMemEval and never the test questions. |
| R3 | R2 top-30, rescored by a cross-encoder reranker, then top 8 | |
| R4 | R0 top-30 plus the reranker (no vectors) | added because it needs no vector store at all. If it wins, it is the simplest change. |

Models (licences from the Hugging Face model cards, sizes from the GGUF file lists, 2026-12-17). At most 2 embedders x 2 rerankers, to keep the grid small:

| Role | Model | Licence | GGUF size | Why |
|---|---|---|---|---|
| embedder, small | bge-small-en-v1.5 Q8_0 | MIT | 37 MB | 384 dims, fast on CPU |
| embedder, medium | nomic-embed-text-v1.5 Q8_0 | Apache-2.0 | 146 MB | 768 dims, long context |
| reranker, small | jina-reranker-v1-tiny-en Q8_0 | Apache-2.0 | 37 MB | small enough for CPU |
| reranker, quality | bge-reranker-v2-m3 Q4_K_M | Apache-2.0 | 438 MB | quality ceiling. Dropped if it misses the latency bar on CPU. |
| not used | EmbeddingGemma-300m | Gemma terms, gated | — | not a plain open licence |
| not used | Qwen3-Embedding / Qwen3-Reranker 0.6B | Apache-2.0 | 639 MB each | probably too slow on CPU (see section 4). Only tried if the small ones pass and time allows. |

### 3d. What "better" means (fixed before any run)

An arm X **beats R0** only if all of these hold:

1. recall@8(X) minus recall@8(R0) is at least **+5 points** on **both** the LongMemEval subset and our planted set, and the 95% paired-bootstrap interval of that difference is entirely above 0. The bootstrap uses 10,000 resamples over questions, seed 20261217.
2. On the exact-token subset, recall@8 drops by no more than 2 points.
3. Query latency on CPU, measured at the size of the largest chat on the owner's Mac: p95 ≤ 250 ms without a reranker, ≤ 1,000 ms with one.
4. Indexing in the background costs on average ≤ 50 ms per message on CPU.

If several arms pass, take the simplest (R4, then R2, then R3). No other metric, subset or k may be picked after seeing the results. Everything is reported, including the arms that lose.

Spread:

- Retrieval has no sampling. Every arm runs twice with fixed `-t` threads and batch size, and the two rankings must be identical. A mismatch is reported and the run is investigated before any comparison.
- On the planted set, each seed is reported on its own, so the spread across worlds is visible.

### 3e. Taking the winner end to end

Only if an arm passes 3d:

- It is built behind a preference, off by default (slice 5).
- It runs as a new memeval arm, A3 plus Rx, against A3: same 3 seeds x 3 repeats, same saved summaries and nodes, paired per run.
- Adopted only if the median paired difference is ≥ +3 points, at least 7 of 9 runs are not worse, and the per-call `search_hit` rate is up.
- Expected result, said now: the end-to-end change will be small, because the model rarely searches (section 2). See owner question 5.

## 4. Constraints, with evidence

| Constraint | Finding | Plan |
|---|---|---|
| The store is standard library only | `store/pyproject.toml:6` `dependencies = []` | No new Python package. Embeddings and reranking come from **llama-server**, which already runs Margin's models: `--embedding`, `--pooling`, `--rerank` (checked in the local `llama-server --help`). The client is `urllib`. |
| Where vectors live | Brute-force cosine in plain Python (`array('f')`, `sum(map(mul))`) on this Mac, 384 dims: **12 ms for 2,000 vectors, 125 ms for 20,000** (micro-benchmark, 2026-12-17). 384 dims x 4 bytes = 1.5 KB per chunk. | **Plain tables first**: `vec_chunks(conv, key, chunk, blob)` in its own file beside the FTS file under `index/`, derived data, rebuilt like the FTS rows (`fts_files.py:55-63`). Per-chat search (notebook, episodes) stays well under the bar. Workspace-wide `search_chats` grows linearly (about 600 ms at 100,000 chunks), so slice 5 measures the real size first. sqlite-vec (MIT/Apache-2.0, a C extension) only if brute force misses the bar. The store's Python 3.12.13 with SQLite 3.53.1 has `enable_load_extension`, but the packaged app's interpreter must be checked first. int8 storage cuts the size by 4x if needed. |
| CPU, not GPU (C-113) | `ondemand.py:83` notes that the summary model took 150 s on CPU against 14 s on GPU for a page summary. Big models on CPU are slow. | Every embedder and reranker runs with `-ngl 0` on a free port through an on-demand server (`ondemand.py`), never 8123 or 8124. Slice 3 **measures** tokens per second on CPU before choosing the subset, and any model that misses the bar is dropped, not moved to the GPU. The 37 MB models are the expected fit; the 438 MB reranker may not be. |
| Indexing cost | not measured yet | Embedding happens in the background after a message is stored, never on the send path, in its own lane. The small summary lane (`small_lane.py`) stays free. Backfill of old chats is a night job. |
| Privacy | `docs_fts` never holds tool output (`fts.py:4-5`). The notebook and episode indexes do hold **public** tool results, with private ones already redacted (`fts_files.py:6`, `episodes.py:117-118`, `notebook.py:170`). | Rule: **a vector index holds exactly the text of the FTS index beside it, never more.** It is derived from the same redacted text, lives in the same `index/` folder with private file modes, and is deleted with the chat. A private chat gets no vectors. Models run on this Mac and nothing leaves it. The datasets are public. |
| Licences | LongMemEval MIT; LoCoMo CC BY-NC 4.0; models above MIT / Apache-2.0 | Credit in `THIRD_PARTY_NOTICES.md` if a model ever ships. Benchmark-only use ships nothing. |

## 5. Cost, time, machine

| Stage | Runs on | Time (estimate) | Needs the owner's go |
|---|---|---|---|
| 1 A3 run (36 node calls, then 3 arms x 9 runs) | GPU: small model, then Qwen3.5-9B on free ports, under `heavy.sh` | about 20 to 40 min of nodes, plus about 2 h of answers in 2 shards (the baseline's 3 arms took about 2 h) | **yes, night run** |
| 2 R0 on all sets | CPU, seconds to minutes | under 10 min | no |
| 3 throughput probe (1,000 turns per model) | CPU | under 30 min | no (daytime, `nice`) |
| 4 embedding cache for the pinned subset, then R1 to R4 | CPU only | sized to under 4 h; arms after the cache take minutes | **yes, night run** |
| 5 end-to-end A3 plus Rx (only if a winner) | GPU, like stage 1 | about 1.5 h (2 arms) | **yes, night run** |
| Downloads | — | about 0.3 GB of data (LongMemEval-S and LoCoMo), about 0.66 GB of models | no, outside the repo |

The machine is the owner's Mac (48 GB, 18 cores). One model at a time on the GPU. The owner's running app, data folder and ports are never touched, and the work folder is refused inside the live data folder (`memory_eval.py:121-123`).

## 6. Slices

| # | Slice | Risk | Test definition of done |
|---|---|---|---|
| 1 | Harness: record `search_hit` per search call, then the A3 night run and `docs/evals/memory-a3-<date>.md` | LOW (tests and docs) | An offline test with the scripted fake model asserts that `search_hit` is true when the planted page is in the result and false when it is not. Existing `test_memory_eval_long.py` stays green. The report has A0, A2 and A3 medians, the spread, and the paired differences. |
| 2 | Retrieval bench with R0 only: LongMemEval and LoCoMo loaders, the planted-set builder, scoring, bootstrap, pinned subset ids. Fix the stale `search.sqlite` line. | LOW | An invented fixture (about 6 documents, 4 questions) gives exact recall@8 and MRR values asserted in pytest. Two runs give byte-identical output. A loader test runs on a 2-item invented file in the LongMemEval shape. |
| 3 | Local model client (llama-server `-ngl 0`, `--embedding` / `--rerank`), embedding cache, arms R1 to R4, latency and throughput probe | LOW (benchmark code, no product change) | A fake HTTP server returning fixed vectors and scores gives an exact ranking for R1, R2 (RRF hand-checked), R3 and R4. The cache test asserts no second call for the same text. No new entry in `pyproject.toml`. |
| 4 | Night run and `docs/evals/retrieval-compare-<date>.md`, with the other-harness adapters (section 7) | LOW | The report gives every arm on every set: recall@8, MRR, the paired difference with its 95% interval, latency, indexing cost, and the pass or fail verdict against 3d. |
| 5 | Only if an arm passes: vector table plus background embedding plus hybrid behind a preference (off), then the end-to-end A3 plus Rx run | MEDIUM (a new derived index, a background job, privacy) | Unit tests: vectors are written only for text already in the FTS index (a private tool result is never embedded); deleting a chat removes its vectors; a rebuild is idempotent; the off preference gives byte-identical R0 results. The end-to-end report is judged against 3e. |

**If no arm passes:** we keep FTS5, merge slices 1 to 4 (the benchmark stays as a regression check), record the numbers in `docs/evals`, and close C-434 with them. Cheaper word-level fixes, such as a stemming or vocabulary fallback for the "supplier"/"supplies" case, go on their own board line, measured on the same benchmark.

## 7. Other harnesses

| Harness | Memory and retrieval (from source) | Verified at |
|---|---|---|
| opencode | Session titles and message text (user, assistant **and compaction** messages) in an FTS5 table kept by triggers. bm25 with column weights `(3.0, 2.0, 1.5, 1.0)`. No embeddings found. | `packages/core/src/session/search-index.ts:1-40`, `search.ts:220-233`, commit 73572288 |
| pi | Message index in FTS5 (`message_search`). BM25 in code for tool search. No embeddings found. | `apps/p2/plugins/search/db.ts:1,43`; `packages/durable/src/search.ts:1-30`, commit b9aae3596 |
| codex | No search index. A background pipeline has a model extract a `raw_memory` and a `rollout_summary` per past session, then consolidates them. A memory summary goes into the instructions, and the memory `search` tool is a plain substring match over the memory files. | `codex-rs/memories/README.md`; `ext/memories/templates/memories/read_path_v2.md:43`; `ext/memories/src/local/search.rs:288`, commit 8e5955e |
| Letta (MemGPT), mem0, Zep / Graphiti, Continue, Aider, Claude Code | Known from their public docs to use vector stores, graphs, hybrid search with rerankers, or plain files. | **Not verified from source here.** Clone before quoting. |

So far none of the three verified harnesses uses embeddings. Two use FTS5 like Margin, and one uses model-written memories plus substring search.

**A fair, like-for-like comparison** comes in two layers:

1. **Retrieval layer (slice 4, cheap).** A small adapter re-implements each harness's ranking on our benchmark: the same corpus, queries and k, scored by recall@8. The three adapters are opencode's FTS5 weights and query building, pi's default bm25, and codex's substring match. Each adapter cites the source lines it copies. This compares search methods without any model, so it is fair.
2. **End to end (later, owner's go).** Each harness gets the same local chat model (Qwen3.5-9B through llama-server's OpenAI API), and is asked the LongMemEval-S subset scored by code where the answer is a short value. A judge model never counts alone (memory-v2 section 12.2). This is costly and less fair, because prompts and tools differ, so it is not part of C-434's decision.

## 8. Open questions for the owner

1. **LoCoMo is non-commercial (CC BY-NC 4.0).** Use it for internal measurement only, never committed and with only aggregate numbers published? *Recommended: yes.* LongMemEval (MIT) is the primary set.
2. **Two night runs:** slice 1 (A3, GPU, about 2.5 h) and slice 4 (CPU embedding, at most 4 h). OK to leave your chat model loaded during slice 1, as in the 2026-12-09 baseline? *Recommended: yes, one night each, slice 1 first.*
3. **CPU only for embedding and reranking (C-113), even if it rules out the 438 MB reranker?** *Recommended: yes. Drop a model that is too slow rather than use the GPU.*
4. **Is the pass bar right** (+5 points recall@8 on both sets, 95% interval above 0, no loss on exact codes, latency caps)? *Recommended: yes, fixed before any run.*
5. **What if hybrid passes the retrieval bench but end to end shows no gain** (the model rarely searches)? *Recommended: do not ship it then. Record the result, and treat "get the model to search, or put facts in front of it" as the bigger lever. A1 pins gave +39 points.*

## 9. Decisions and setup state (2026-12-17, after the owner's review)

Decided by the owner in conversation:

- **Main public set: LongMemEval-S.** LoCoMo is secondary and RULER-style needle tests are dropped (they measure a model's long context, not a memory system). MemoryAgentBench and LongMemEval-V2 are looked at after the first results.
- **Run order changes.** First run LongMemEval on the **current architecture** (arm R0, FTS5 as today) to get a baseline, then compare hybrid and reranking against it. Slice 2 therefore runs **before** slice 1 (the A3 night run, C-174), which does not depend on any public set.
- **Built inside Margin first, extracted later.** The benchmark code lives in this repo behind one narrow interface ("given a corpus and a question, return ranked pieces"). When we compare other harnesses it moves to its own repo; by then we know what the interface needs.
- **The data stays out of git.** It is in a folder outside every repo, listed in `.gitignore`, with the checksums below. The repo holds code, scripts, the pinned subset ids and result tables only.
- **The owner reviews every step.** Setup is done step by step in one conversation, with no agents, and each step is shown before the next.

Questions 1 to 5 in section 8 are **not yet answered**; their recommendations stand as proposals.

What was downloaded (checked against the server's reported size, MIT per the dataset card):

| File | Bytes | SHA-256 |
|---|---|---|
| `longmemeval_s_cleaned.json` | 277,383,467 | `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442` |
| `longmemeval_oracle.json` | 15,388,478 | `821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c` |

What the S file holds (measured, not taken from the paper): 500 questions; 38 to 62 sessions each (median 48) and a median of 491 turns; 30 abstention questions (id ends `_abs`). Types: multi-session 133, temporal-reasoning 133, knowledge-update 78, single-session-user 70, single-session-assistant 56, single-session-preference 30 (six types in the data; sources describe five or seven). Evidence sessions per question: 1 for 176, 2 for 250, 3 to 6 for 74. Each turn has `role` and `content`; evidence turns carry `has_answer`. Every question, the 30 abstention ones included, lists at least one evidence session, so session-level recall is defined for all 500. For an abstention question the right answer is "not mentioned", so whether to score it in recall is a choice to make before the first run (the plan in 3b leaves them out); that choice is open.
