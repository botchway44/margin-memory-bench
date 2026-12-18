# LongMemEval end to end through Margin's memory path (C-434 follow-up)

Status: plan, nothing built. Board line C-434. Builds on `docs/plans/memory-search-compare.md` (the retrieval-only bench, arms R0 to R4) and the memeval harness (`store/tests/memeval/`). Related: C-174 (A3), C-163 (public sets).

Owner, 2026-12-17: "we should be able to benchmark our harness with both the retrievals from the paper and see how it compares, because what makes this harness different is the memory, notes, auto pins etc., and we need to compare how that performs with different kinds of retrievals". And: "a local model is small and its compactions will definitely be a lot, my default is a 64K context window, but after all those compactions are we able to retrieve the right info; if that works the compactions don't matter".

Evidence rule: `file:line` is this branch (feature/retrieval-bench). **[measured]** = run on this Mac today; **[computed]** = arithmetic from file metadata; **[guess]** = to be replaced by the pilot; **[not verified]** = could not check.

## 0. Headline

Feed each LongMemEval-S haystack, turn by turn, into the memory path the app really runs (compaction by the 70% rule, episodes, summary tree, notebook, automatic pins), then ask the question with Margin's tools and grade it with the paper's own prompts. Two findings change the design:

1. **At 64K an S haystack compacts only about 3 times, not "a lot"** [measured, section 4]. A third of the haystack is still live when the question comes, so at 64K about half the questions have some evidence still in front of the model. 64K stays the main run (owner's default), but **16K (about 27 compactions, 4 of them lossy re-summaries) is where "after all those compactions" is really tested**. Results are split by "evidence folded" vs "evidence still live".
2. **The notebook already indexes the whole haystack**, compaction or not (`runner.py:98-102`). So `notebook_search` is the retrieval seam: a better search reaches folded facts without touching compaction. That is where R0 to R3 plug in.

Recommended: build slices 1 to 5 (benchmark code only), run the 3-question pilot to measure time, then one night run of 36 questions.

## 1. The question and the design

**Question:** after Margin compacts a long chat on a small local model, can it still get the right fact back, and which memory layer and which search make the difference?

**Design.** One LongMemEval question = one Margin chat. Its ~48 haystack sessions are concatenated in order into one chat (the owner's case: one long chat that keeps compacting). Assistant turns come from the dataset, so feeding needs **no chat model**: only the summary model (compactions, tree nodes) and code (notebook, episodes, ledger, pins). Then the question is asked once, with the tools, and graded.

| Piece | Reused as is | Needs an adapter or a fix |
|---|---|---|
| Notebook sync, episodes, ledger, tree | `runner.make_setup` (`runner.py:97-117`): `Notebook.sync`, `save_episode`, `record_episode`, `upgrade` | takes a `World`; adapter builds one (below) |
| Summaries and nodes | `runner.stage1`, `stage1_nodes` (`runner.py:35-85`), cached on disk | the summary input cap (difference D3) |
| Context at question time | `compaction.build_context` (`compaction.py:115-124`) | notes over 5,000 tokens (D4); A4 pins block (section 2) |
| Asking with tools | `runner.ask` (`runner.py:120-147`), `tools.ToolBox` (`tools.py:39-116`) | `search_hit` needs gold pages, not a regex (`runner.py:143-145`, `scoring.py:41-43`); seam (section 2) |
| Data | `retbench.longmemeval.Question/Session/Turn` (`longmemeval.py:20-62`), `stream` (`:151`) | none |

**Adapter (LongMemEval -> World).** `World` needs `messages` (dicts with `id`, `role`, `content`, `timestamp`), `segments`, `items`, `window`, `live_ends` (`world.py:51-65`). The adapter:
- makes one message per turn, ids `s{session}-t{turn}`, `timestamp` from the session date (`Session.date`); the first user turn of each session starts with `[Session date: <date>]`, and the question message starts with `Current date: <question_date>`, as the paper's reader prompt does (temporal questions need dates; the app shows no dates to the model by itself [not verified]);
- places compactions by **the app's rule**, not `world_long`'s: before each user send, compact if `ceil(chars/3.5)` of the branch since the last compaction plus the notes `> 0.7 * window` (`index.svelte.ts:1770-1779,1996`; `compaction.ts:150-165`). `world_long` uses per-kind measured constants and a stand-in summary (`world_long.py:65-75,211`; `tokens.py:11`), which matches the server's count but not the app's decision;
- builds one `Item` per question: `expect` = the escaped gold answer when it is a short string (section 5), `planted_at` = first `has_answer` turn, plus a new field `gold_pages` (notebook pages of `has_answer` turns) so `search_hit` means "a result listed an evidence page".

**Does `memeval/compaction.py` mirror the app?** Mostly; the constants are string-compared with the TypeScript by a test (`compaction.py:1-2`). Differences found:

| # | App | Harness | Matters here? |
|---|---|---|---|
| D1 | compacts when estimate `>` threshold (`index.svelte.ts:1996`) | `>=` (`compaction.py:103-105`) | tiny; adapter uses `>` |
| D2 | estimate = chars/3.5 x `tokenScale()` + notes + learning-memory text (`index.svelte.ts:1770-1779`); scale only grows (`token-scale.ts:19-23`) | `world_long` places points with per-kind constants | yes: adapter uses the app's rule, reports the server's real count |
| D3 | summary request cut to `min(0.75 x window, writer input)`; local-small writer input is 24,000 tokens (`index.svelte.ts:2143-2150`, `providers.py:48`); long messages lose their middle (`context-fit.ts:190-225`); summary server runs at `-c 32768` (`ondemand.py:88`) | whole segment sent, summary server at `-c window` (`memory_eval.py:39`, `runner.py:48`) | **yes at 64K**: a segment is ~41k tokens, the app summarizes a cut 24k. Port `fitForSummary`, run the summary server at 32768 |
| D4 | notes over 5,000 tokens: the next compaction re-summarizes everything (`compaction.ts:264-276`, `index.svelte.ts:2118-2121`) | always appends; only flags `notes_over_limit` (`compaction.py:67-69,100`) | yes at 16K/32K (section 4); port it |
| D5 | `notebook_search` prints the score only when > 0; description says "any case; plurals match" (`notebook-tool.ts:69,87`) | always prints score; shorter description (`tools.py:23,85`) | small; align both |
| D6 | the route also returns episode hits, but the UI formatter drops them (`notebook_routes.py:55-58`, `notebook-tool.ts:58-70`) | notebook pages only | none; harness matches what the model sees |
| D7 | pins block in the held system message, rebuilt at compaction; new pins go as delta notes on the next user message (`pins-block.ts:1-10,138`) | A1 writes its own "Pinned facts" list (`compaction.py:108-112`) | A4 uses the app's block (section 2) |
| D8 | `search_chats` is FTS5 over other chats | substring stub over one fake chat (`tools.py:96-99`, `runner.py:117`) | none in the one-chat design; leave the stub |

## 2. Memory layers as arms, and the retrieval seam

| Arm | What | Source |
|---|---|---|
| A0 | framed summary + episodes hint + notebook, file and search tools | `arms.py:19` |
| A1 | A0 + **oracle** pins of the planted facts: an upper bound, not the real rules | `arms.py:20`, `compaction.py:108-112` |
| A2 | A0 + ledger | `arms.py:21`. LongMemEval has no tool calls, so the ledger is empty and A2 = A0 apart from one hint clause. **Dropped from the grid** (one sanity run only). |
| A3 | A2 + summary tree, manifest, budget of 2 notes and 1 exact lookup | `arms.py:22`, `tools.py:35-65` |
| **A4 (new)** | A3 + the **real** automatic pins | `autopins.py`, `autopin_rules.py` |

**What the real pin rules do on plain chat** (no tool results):
- Read: only the person's latest message per turn (`autopins.py:89-95,144-167`); tool candidates come from ledger tokens of tool results (`:169-203`), so on LongMemEval they are empty.
- Pin: a user sentence word for word that states a rule (`from now on`, `always/never`, `I prefer`, `call me`, `my name is`, `remember`, `I live in`, `we decided`, ...; `autopin_rules.py:27-41`), or "my/our X is <number or Name>" (`:42,155-157`), or a unit plus "my/our/we have/I have" (`:43-44,158`). A correction replaces a pin on the same topic key (`:161-163`, `autopins.py:156-166`).
- Not read: questions (`autopin_rules.py:23,135-141`), messages over 1,200 characters (`limits.py:72`, `autopin_rules.py:103-111`; about 1% of LongMemEval user turns [measured, first 50 questions]), sentences over 200 characters.
- Expect low coverage: incidental facts ("I've been volunteering for 3 months") match no rule (`_OWNER` wants "i have", not "I've"). **Measured offline in slice 3, before any GPU run.**
- Caps over a 115k-token chat: at most 2 auto pins per reply (`limits.py:71`), 15 auto places and 3,000 characters (`:68-69`); when full, the oldest unedited auto pin moves to Older pins (`pins.py:408-429`). Older pins are not in the block [not verified: read `pins.service.ts` in slice 3]. So only the **last ~15** pinnable sentences survive; facts pinned early churn out.
- The model observer (`pin_observer.py:1-20`) runs a small-model call whenever the rules find nothing on a turn of 8+ words (`autopins.py:232,290-307`, `limits.py:75`): ~500 calls per haystack. **Off in A4**; an "A4+observer" arm only if A4 shows pins matter.

A4 in the harness: replay the feed turn by turn into `AutoPins(PinStore(<temp>))` with `observe(conv, messages_so_far)`; at the question, the system message carries the pins block in the app's format (`pins-block.ts:138`, ported with a fixed token and a string-compare test). Showing all active pins in the block, instead of block plus delta notes, is a small upper bound; said in the report.

**Retrieval seam.** The model reaches stored text through `ToolBox._dispatch` (`tools.py:78-100`): `notebook_search` -> `Notebook.search` (`tools.py:83-85`, FTS5 over one page per turn, `notebook.py:168-174,247-268`); `grep_search`/`read_file` on episode files (regex, no ranking; `tools.py:91-95,106-116`); `search_chats` (stub). Only `notebook_search` ranks, so the arms go there:
- `ToolBox(..., searcher: Callable[[str, str], list[dict]] | None = None)`; `None` keeps `Notebook.search` (byte-identical R0). A searcher returns `[{"page", "score", "snippet"}]`, formatted as today. `make_setup` passes it (`runner.py:117`).
- `memeval/retrieval.py` builds a searcher from a retbench arm. The arms rank one `Question` by `question.text` (`arms.py:42-66`, `arms_dense.py:101-183`), so the adapter makes a `Question` whose sessions are the notebook pages (`Session(id=page, turns=...)`, text from `Notebook._page_parts`), calls `arm.index()` **once** per chat, and per tool call `arm.positions(dataclasses.replace(q, text=query))`. No change to retbench. Top 8, as today (`arms.py:25`).
- R0 FTS5 (today), R1 dense, R2 hybrid RRF k=60, R3 rerank of R2 top 30. Known limit: R3 reranks on user text only (`arms_dense.py:177`), which hurts single-session-assistant questions; report it per type, do not change it mid-study.
- Which embedder and reranker: the winner of the retrieval-only bench (memory-search-compare section 3d). If none won, run R2 with bge-small anyway as a single comparison point.

## 3. Reference points

| Point | What the model gets | Tells us |
|---|---|---|
| **Oracle** | evidence sessions only (`longmemeval_oracle.json`), no tools | ceiling of this model and judge |
| **Floor** | the newest turns that fit 0.9 x window, no summary, no tools | what the window alone gives |
| **Margin path** | A0 / A3 / A4 with R0 (and A4 with Rbest) | what the memory adds |

Headline number: **recovery = (Margin - floor) / (oracle - floor)**, per window. Every result is split by "all evidence folded" vs "some evidence live" (the second is mostly the window's credit, not memory's).

## 4. Window, compactions and memory

Haystack sizes [measured, all 500]: 455k to 514k characters, median 490k, which is 130k to 147k tokens by the app's chars/3.5 (the paper's "~115k" uses another tokenizer). Compactions by the app's rule, with ~1,000 tokens per summary [guess] and 3,000 kept tokens:

| Window | Compactions (median, range) | Lossy re-summaries (D4) | Questions with any evidence still live at the end | Use |
|---|---|---|---|---|
| 16K | 27 (26-29) | 4 | 58 of 500 | stress: "after all those compactions" |
| 32K | 8 (7-8) | 1 | 142 | middle |
| **64K** | **3 (3-3)** | 0 | 265 (88 with all evidence live) | **main run, owner's default** |

The live-evidence counts take the largest live tail, so they are upper bounds [measured from the data, approximate].

**Memory on this Mac** (48 GB unified) [computed from the GGUF headers]:
- Qwen3.5-9B Q4_K_M: file 5.7 GB; 32 layers, full attention every 4th (`full_attention_interval 4`), so 8 attention layers x 4 KV heads x 256 x 2 (K,V) x 2 bytes = **32 KiB per token = 2.0 GiB at 64K** (0.5 GiB at 16K); the 24 linear-attention layers keep a fixed small state. About **8 to 9 GB** with buffers [guess on buffers].
- gemma-4-E4B Q3_K_S: file 3.9 GB; 42 layers, 7 global, sliding window 512 elsewhere, last 18 layers share KV. At `-c 32768`: about 0.5 GiB if llama.cpp honours the sharing, about 0.9 GiB if not [not verified: read the `llama_kv_cache` line in the pilot log]. About **5 GB**.
- With the owner's ~12 GB chat model loaded: 12 + 9 + 5 = 26 GB, under the default Metal working-set limit (~75% of 48 GB) [not verified]. **Fits together, but the GPU is one device**: two GPU jobs at once each run slower. Plan: stage 1 (gemma) for all questions, then stage 2 and 3 (Qwen), one GPU job at a time under `heavy.sh`. The CPU embedding cache for R1-R3 can run alongside either.

Speeds from the 2026-12-09 logs [measured]: Qwen prompt 1,150-1,600 tokens/s at 4-9k; gemma generates ~32 tokens/s. Prompt speed at 45k is not measured.

## 5. Judge

The official script (`src/evaluation/evaluate_qa.py`, LongMemEval repo, MIT; read 2026-12-17 from `main`, commit to be pinned in slice 5) has one prompt per type: single-session-user/assistant and multi-session ("yes if the response contains the correct answer", partial = no); temporal-reasoning (same, off-by-one days/weeks/months not penalized); knowledge-update (old value alongside the updated one is fine); single-session-preference (the answer is a rubric); abstention (`_abs` ids: yes if the response says it cannot answer). Judge settings: temperature 0, `max_tokens` 10, label = `'yes' in reply.lower()`. Paper judges: GPT-4o, GPT-4o-mini or Llama-3.1-70B.

Proposal: vendor those prompts word for word (credited), judge with **local Qwen3.5-9B, thinking off** (a thinking model would spend the 10 tokens thinking). Log the official label and a strict one (reply starts with "yes").

Deterministic pre-check, before the judge: when the gold answer is a number, a date or at most 4 words, normalize both (case, punctuation, number words) and test containment. Abstention: a fixed regex for "not mentioned / I don't know / no information". A pre-check that disagrees with the judge goes to the hand list.

Validation: hand-label every pilot answer and a seeded 40-answer sample of the full run (balanced across types and arms). Use the judge only if agreement is at least 90%; else report pre-check plus hand labels only.

Known risks of a small local judge: leniency on partial answers; the same model judging its own answers; the preference rubric is subjective; "yes" substring (a reply "not yes" passes); long answers past what a 9B reads well; numbers far from the paper's GPT-4o numbers (compare arms with each other, never with the paper's table).

## 6. Subset and cost

Subset: **36 questions, 6 per type**, drawn with seed 20261217 from the 120-question retrieval subset (so retrieval-only numbers exist for the same questions), with abstention questions kept at their share; ids committed in `store/tests/retbench/fixtures/e2e-subset.txt`. 36 only detects large differences (about 15 points); said in every report.

Pilot first: **3 questions** (single-session-user, multi-session, temporal), all conditions, 64K, to **measure** minutes per question. Until then, a guess:

| Stage | Per question at 64K [guess] | Device |
|---|---|---|
| feed: 3 summaries (24k in, ~1k out) + 3 tree nodes | ~6 min | GPU, gemma |
| notebook, episodes, ledger, pins (code) | < 1 min | CPU |
| ask: 6 conditions x ~45k prompt + tool rounds | ~10-15 min | GPU, Qwen |
| judge | < 1 min | GPU, Qwen |
| R1-R3 embedding of the haystack (cached, shared with the retrieval bench) | ~5-10 min | CPU |

So ~20 min per question [guess]: about **12 hours for 36 questions at 64K** if the guess holds; 16K adds ~27 summaries per question (more feed time, shorter asks). If the pilot shows over ~10 h, cut to 24 questions (4 per type) before the night run.

Needs the owner's go: the pilot (GPU, ~1 h) and the night run. Not needed: building and offline tests, the offline pin-coverage count (slice 3), downloads (none new).

## 7. Decision rule (fixed before any run)

Conditions per window: floor, oracle, A0-R0, A3-R0, A4-R0, A4-Rbest (plus A4-R2 if Rbest is R2). One repeat with a fixed seed; the pilot runs 3 repeats to measure repeat noise.
- Metric: judged accuracy (validated), paired per question.
- **X beats Y** only if X gets at least 4 more questions right than Y net (of 36), and the exact two-sided McNemar test on the discordant pairs gives p < 0.05. Otherwise "no difference shown".
- Questions: (1) does the Margin path beat the floor at 64K and at 16K; (2) A3 vs A0 (tree), A4 vs A3 (real pins); (3) A4-Rbest vs A4-R0 (retrieval).
- Report: accuracy per condition and per type with counts; recovery (section 3); the folded/live split; `search_hit` rate and searches per question; pins made, survived and holding evidence; minutes per question; judge agreement; every condition, including the ones that lose.
- If nothing beats FTS5 (R0): keep FTS5, record it, and the next lever is getting the model to search or putting facts in front of it (pins, tree), not the ranker. The retrieval code stays as a benchmark.

## 8. Slices

All are benchmark code under `store/tests/` (no product change): **LOW**. No e2e (no user flow changes). The offline tests add seconds to the existing store-tests job, which already runs on any `store/**` PR (`.github/workflows/store-tests.yml:6-11`); no new job, no scheduled run.

| # | Slice | Test definition of done |
|---|---|---|
| 1 | Adapter `memeval/longmemeval_world.py`: Question -> World, dates, app-rule compaction points (D1, D2), `gold_pages` | A 2-question invented LongMemEval-shaped fixture: compaction points equal hand-computed indexes at windows 2k and 4k; date lines present; same input gives byte-identical messages; `search_hit` true only when a gold page is listed |
| 2 | Parity fixes: port `fitForSummary` and the re-summary over 5,000 tokens (D3, D4), D5 strings | Python vs TypeScript string-compare tests (as `compaction.py:1-2` does); a fixture where notes pass 5,000 tokens triggers one full re-summary; a 40k-token segment is cut under 24k with the middle note |
| 3 | A4: replay `AutoPins` over the feed, app pins block; offline coverage script (share of evidence turns pinned, pins that survive to the question) | "my budget is 48,500 cedis" pinned, "I've been volunteering for 3 months" not; 20 pinnable turns leave 15 active and 5 older; block string equals the TypeScript output for a fixed token |
| 4 | Seam: `ToolBox(searcher=...)`, `memeval/retrieval.py` for R0-R3 over notebook pages | With `searcher=None`, `notebook_search` output is byte-identical to today; the fake llama server (as in `test_retbench_models.py`) gives an exact hand-checked order for R1, R2 and R3; `index` is called once per chat |
| 5 | Judge, pre-check, runner `store/tests/longmemeval_e2e.py` (stages feed / ask / judge, floor and oracle, resumable jsonl, report) | Scripted server (`scripted.py`) answers and judges: report numbers hand-checked on 3 fake questions; vendored prompts pinned by sha256; pre-check cases (number words, dates, abstention); stage outputs reused on rerun |
| 6 | Pilot (3 questions, owner's go) | measured minutes per stage, judge agreement on all pilot answers, KV lines from the logs; plan section 6 updated |
| 7 | Night run(s) + `docs/evals/longmemeval-e2e-<date>.md` | report has every condition and section 7's verdicts |

## 9. Open questions for the owner

1. **Is 16K worth a second night**, since 64K compacts only ~3 times per haystack? *Recommended: yes, after 64K; it is the real "many compactions" test.*
2. **Dates in the text** (`[Session date: ...]` per session, `Current date:` on the question), as the paper does? *Recommended: yes; otherwise temporal questions are unanswerable for every arm.*
3. **Local Qwen3.5-9B as judge**, validated by hand at 90% agreement, instead of an outside model? *Recommended: yes; nothing leaves the Mac, and arms are compared with each other.*
4. **Pin observer off in A4** (it would make ~500 small-model calls per haystack)? *Recommended: off; add it only if A4 shows pins matter.*
5. **36 questions, one repeat**, knowing it detects only large differences? *Recommended: yes for the first night; grow only the comparison that looks close.*
