# Does hybrid search find more than SQLite FTS5? A retrieval comparison on LongMemEval

Run on 2026-12-17 for board line C-434. This folder holds the result, the exact method, the data checksums and every raw output, so the run can be repeated. Plan: `docs/plans/memory-search-compare.md` (the pass bar was written before any run). Code: `src/margin_bench/retrieval/` (in this repository; when the run was made it was `store/tests/retbench/`, `store/tests/retrieval_eval.py`, `retrieval_paired.py`, `retrieval_crosscheck.py` in the Margin repository, see `docs/PROVENANCE.md`). The text below is the 2026-12-17 write-up as it was; only the commands and paths in this paragraph and in "Replicate" were updated for the move.

## The question

Margin finds old text with SQLite FTS5 (porter stemming, bm25 ranking, the person's own words weighted 3x). It has no embeddings. Does adding meaning-based search (a small embedding model, fused with FTS5), or a reranker, put the right earlier session in the top results more often?

This measures **retrieval only**: given a question and the chat sessions of one user, does the search return the session that holds the answer? No chat model, no summaries and no answers are involved. It does not measure whether Margin's memory (compaction, summary tree, pins) preserves a fact. That is the end-to-end test described in `docs/plans/memory-e2e-longmemeval.md`.

## Method

- **Data:** LongMemEval (MIT licence), the `-S` split (about 50 sessions, 115k tokens per question) and the `-M` split (about 500 sessions per question), 500 questions each. Main runs use the cleaned release (`xiaowu0162/longmemeval-cleaned`); the original release gives the same numbers within about one point (see "Checks").
- **Protocol:** the official one. Reproduced from the authors' scripts `src/retrieval/run_retrieval.py` and `eval_utils.py`: one document per session made of the user's turns joined by a space; abstention questions and questions with no evidence on a user turn are not scored (419 of 500 are scored); metrics recall_any, all-or-nothing recall_all and ndcg_any at k = 1, 3, 5, 8, 10, 30, 50. k = 8 is what Margin's search returns today.
- **Arms:**

| Arm | What it is |
|---|---|
| R0 FTS5 | Margin's shipped search: `chatstore.fts_files.FileIndex`, SQLite FTS5, tokenizer `porter unicode61`, bm25 with the user column weighted 3x. The baseline. |
| R0 FTS5 user+assistant | The same index with the assistant's turns in a second column, as the notebook stores a page. |
| Plain BM25 | The paper's `flat-bm25` (`rank_bm25` BM25Okapi, whitespace tokens, no stemming), reproduced in plain Python. |
| R1 dense | Each user turn cut into passages, embedded; a session scores its best passage's cosine with the question. bge-small-en-v1.5 (Q8_0) or nomic-embed-text-v1.5 (Q8_0). |
| R2 hybrid | Reciprocal rank fusion (k = 60, equal weights, first 50 of each list) of FTS5 and dense. Also with the paper's plain BM25 in place of FTS5. |
| R3 / R4 | The first 30 of the hybrid (R3) or of FTS5 (R4), rescored by jina-reranker-v1-tiny-en (Q8_0). |

- **Models:** run with llama.cpp `llama-server` (build 12774, commit 171527522) on CPU only (`-ngl 0`, 3 to 4 threads); each text is embedded once and cached. Licences from the model cards: bge-small MIT; nomic, jina-reranker-tiny and bge-reranker-v2-m3 Apache-2.0. Not run: bge-reranker-v2-m3 (about 20 s per question on this CPU) and nomic on the M split (about 5 hours).
- **Statistics:** every comparison is paired per question against FTS5. The tables give the mean difference in points, a 95% percentile bootstrap interval (10,000 resamples, seed 20261217) and the number of questions the arm wins and loses. `retrieval_paired.py` rebuilds them from the saved per-question scores.
- **Machine:** Apple M5 Pro, 48 GB, macOS; Python 3.12; the Margin chat model stayed loaded and other builds ran alongside, so the latencies below are indicative only.

## Results (k = 8, 419 scored questions)

### S split (about 50 sessions per question)

| Arm | recall_any | recall_all | ndcg | query p50 |
|---|---|---|---|---|
| **FTS5 (today)** | 0.967 | 0.900 | 0.898 | 4 ms |
| Plain BM25 (the paper's) | 0.916 | 0.802 | 0.789 | 0.1 ms |
| FTS5, user+assistant text | 0.974 | 0.828 | 0.857 | 19 ms |
| Dense, bge-small | 0.981 | 0.957 | 0.927 | 6 ms |
| Dense, nomic | 0.990 | 0.957 | 0.934 | 13 ms |
| **Hybrid FTS5 + bge-small** | 0.986 | 0.962 | 0.934 | 7 ms |
| Hybrid FTS5 + nomic | 0.983 | 0.947 | 0.936 | 9 ms |
| Hybrid FTS5 + bge-small, jina rerank | 0.983 | 0.928 | 0.925 | 832 ms |
| FTS5, jina rerank | 0.971 | 0.902 | 0.910 | 761 ms |
| Hybrid plain BM25 + bge-small | 0.969 | 0.900 | 0.885 | not timed |

Paired against FTS5 (points, 95% interval, wins/losses):

| Arm | recall_any | recall_all | ndcg |
|---|---|---|---|
| Plain BM25 | −5.0 [−7.6, −2.6] 5/26 | −9.8 [−13.8, −6.0] 17/58 | −10.9 [−13.8, −8.1] |
| FTS5, user+assistant | +0.7 [−1.0, +2.4] | −7.2 [−10.5, −3.8] 12/42 | −4.1 [−6.1, −2.1] |
| Dense bge-small | +1.4 [−0.7, +3.6] | +5.7 [+2.4, +9.1] 38/14 | +2.9 [+0.5, +5.3] |
| Dense nomic | +2.4 [+0.7, +4.3] | +5.7 [+2.6, +9.1] 38/14 | +3.7 [+1.5, +5.9] |
| **Hybrid FTS5 + bge-small** | **+1.9 [+0.7, +3.3] 8/0** | **+6.2 [+3.8, +8.6] 27/1** | **+3.7 [+2.3, +5.1]** |
| Hybrid FTS5 + nomic | +1.7 [+0.5, +2.9] 7/0 | +4.8 [+2.4, +7.4] 24/4 | +3.9 [+2.5, +5.4] |
| Hybrid plain BM25 + bge-small | +0.2 [−1.7, +2.1] 10/9 | +0.0 [−3.3, +3.3] 25/25 | −1.2 [−3.4, +1.0] |

### M split (about 500 sessions per question)

| Arm | recall_any | recall_all | ndcg | query p50 |
|---|---|---|---|---|
| **FTS5 (today)** | 0.926 | 0.776 | 0.778 | 39 ms |
| Plain BM25 | 0.800 | 0.649 | 0.636 | 1 ms |
| Dense bge-small | 0.914 | 0.785 | 0.739 | 25 ms |
| **Hybrid FTS5 + bge-small** | 0.936 | 0.823 | 0.804 | 63 ms |
| Hybrid plain BM25 + bge-small | 0.885 | 0.745 | 0.731 | not timed |

Paired against FTS5:

| Arm | recall_any | recall_all | ndcg |
|---|---|---|---|
| Plain BM25 | −12.6 [−16.2, −9.1] 5/58 | −12.6 [−17.2, −8.1] 26/79 | −14.2 [−17.4, −11.0] |
| Dense bge-small | −1.2 [−4.1, +1.7] | +1.0 [−3.1, +5.3] | −3.9 [−6.9, −0.9] |
| **Hybrid FTS5 + bge-small** | +1.0 [−1.2, +3.1] 13/9 | **+4.8 [+1.4, +8.1] 35/15** | **+2.6 [+0.4, +4.7]** |
| Hybrid plain BM25 + bge-small | −4.1 [−6.9, −1.2] 12/29 | −3.1 [−7.2, +1.0] | −4.8 [−7.5, −2.1] |

### By question type (hybrid FTS5 + bge-small vs FTS5, recall_any / recall_all at k = 8)

| Type (n) | S: FTS5 | S: hybrid | M: FTS5 | M: hybrid |
|---|---|---|---|---|
| knowledge-update (72) | 0.99 / 0.90 | 1.00 / 1.00 | 0.99 / 0.85 | 1.00 / 0.96 |
| multi-session (121) | 0.98 / 0.85 | 1.00 / 0.94 | 0.97 / 0.65 | 0.97 / 0.71 |
| single-session-preference (30) | 0.80 / 0.80 | 0.90 / 0.90 | 0.70 / 0.70 | 0.73 / 0.73 |
| single-session-user (64) | 1.00 / 1.00 | 1.00 / 1.00 | 0.97 / 0.97 | 0.95 / 0.95 |
| temporal-reasoning (127) | 0.96 / 0.91 | 0.98 / 0.95 | 0.88 / 0.76 | 0.91 / 0.80 |
| single-session-assistant (5) | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |

## What the results say, and what they do not

1. **Hybrid (FTS5 + a small dense model) beats FTS5 alone** on the measures that need every evidence session (recall_all +6.2 on S, +4.8 on M) and on ranking quality (ndcg +3.7 and +2.6). The intervals exclude zero on both splits. On S it wins on 27 questions and loses on 1.
2. **On recall_any the gain is small** (+1.9 on S, significant; +1.0 on M, not significant). The `-S` split is close to its ceiling (FTS5 already finds a gold session in the top 8 for 96.7% of questions).
3. **Dense search alone is not enough on the harder split.** On M it is no better than FTS5 and worse on ndcg and on single-session-user questions. Keeping FTS5 in the fusion is what makes it safe.
4. **The FTS5 side matters.** Hybrid with the paper's plain BM25 is clearly worse than hybrid with FTS5 (M: recall_any −5.0, recall_all −7.9, ndcg −7.4) and no better than FTS5 alone. Stemming, stop words and the user-word weighting help the fusion, not only the lexical ranking.
5. **Adding the assistant's text to the FTS5 index hurts** (recall_all −7.2 on S). This was tested on FTS5 only.
6. **The small reranker (jina-reranker-v1-tiny) does not help** and costs about 0.8 s per query on CPU.
7. **Not shown:**
   - The plan's pass bar (+5 points recall_any on both a public set and our own planted-fact set) is not met: recall_any gains are below 5 points, and our planted set was not built. By the plan's own wording, hybrid does not yet pass. The recall_all gain does clear 5 points on S.
   - Nothing here shows that better retrieval improves Margin's answers. In the 2026-12-09 memory baseline the model searched on about 4% of questions and most facts were lost at compaction, so retrieval may not be the bottleneck.
   - Exact strings (error codes, file names), where meaning-based search is weakest, were not tested.
   - Only bge-small was run on M. The quality reranker bge-reranker-v2-m3 was not run.

## Checks that make the numbers trustworthy

- **Metric code:** the scores were compared with the authors' own `eval_utils.py` on 7,542 comparisons (random rankings, all k): 0 mismatches in recall_any and recall_all, largest ndcg difference 1.1e-16. The set of scored questions is identical (419). `retrieval_crosscheck.py` repeats this (needs `numpy<2` and `rank-bm25`, and a copy of the authors' `eval_utils.py`).
- **BM25 reproduction:** our implementation differs from `rank_bm25` by at most 7e-13 in score over 188 questions.
- **Offline tests:** 41 tests with hand-worked expected numbers (`test_retbench.py`, `test_retbench_models.py`); planted bugs in the scorer and in the fusion turned them red.
- **Chance level:** a random ranker scores recall_any@8 of about 0.29 (0.25 to 0.33 over 20 repeats) on S.
- **Original vs cleaned data:** official BM25 gives recall_any@5 of 0.883 (original S) and 0.888 (cleaned S); 0.745 and 0.752 on M. FTS5 differs by about one point or less (M, all-sessions recall 0.699 against 0.711). The raw reports are in `raw/original-data-*.report.txt`.
- **Not reproduced:** the paper's Table 9 BM25 numbers on M (recall@5 0.634, @10 0.710, ndcg@5 0.516, @10 0.540). Ours: share-of-gold-found 0.657 and 0.731, recall_any 0.745 and 0.804, ndcg 0.599 and 0.626 on original M. The table does not say which split it uses or whether "recall" is any or all, so I could not align them. The metric code matches the authors' code exactly, so the gap is in what the table measured, not in the scoring.
- **Duplicate sessions:** 13 of 500 cleaned-S questions list the same session twice (exact copies, never gold). As in the authors' script they stay two documents.

## Repeat it

```
# data (outside git; about 3 GB; MIT)
# https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned : longmemeval_s_cleaned.json, longmemeval_m_cleaned.json
# put them in ~/margin-bench-data/longmemeval/ (or set MARGIN_BENCH_DATA) and compare with SHA256SUMS below
# models (GGUF, in ~/margin-bench-data/models/): bge-small-en-v1.5-q8_0 (CompendiumLabs/bge-small-en-v1.5-gguf),
#   nomic-embed-text-v1.5.Q8_0 (nomic-ai/nomic-embed-text-v1.5-GGUF), jina-reranker-v1-tiny-en-Q8_0 (gpustack/jina-reranker-v1-tiny-en-GGUF)
export MARGIN_REPO=<path to a clone of botchway44/margin>   # the FTS5 arms read Margin's chatstore.fts_files from it
uv run python -m margin_bench.retrieval.evaluate --arms r0-user,r0-both,bm25-official,r1-bge,r1-nomic,r2-bge,r2-nomic,r3-bge-jina,r3-nomic-jina,r4-jina   # S, about 1 hour on CPU
uv run python -m margin_bench.retrieval.evaluate --split m --arms r0-user,bm25-official,r1-bge,r2-bge --threads 3 --dump m.jsonl                           # M, about 1 to 2 hours
uv run python -m margin_bench.retrieval.evaluate --split s --arms r0-user,r2-bge,r2-bm25-bge --dump hyb.jsonl                                              # hybrid with plain BM25
uv run python -m margin_bench.retrieval.paired raw/level1-S.scores.jsonl.gz                                                                           # paired intervals
```

Output is deterministic (questions in file order, no sampling); only the timing lines vary between runs. Embeddings are cached on disk by model and exact text, so a second run is fast.

### Checksums (SHA-256, first 16 characters)

| File | SHA-256 |
|---|---|
| longmemeval_s_cleaned.json | d6f21ea9d60a0d56 |
| longmemeval_m_cleaned.json | 9d79e5524794a2e6 |
| longmemeval_oracle.json | 821a2034d219ab45 |
| longmemeval_s.json (original) | 08d8dad4be43ee20 |
| longmemeval_m.json (original) | fb5413e3b077c629 |
| bge-small-en-v1.5-q8_0.gguf | ec38e8da142596ba |
| nomic-embed-text-v1.5.Q8_0.gguf | 3e24342164b3d949 |
| jina-reranker-v1-tiny-en-Q8_0.gguf | 0defc1f8a1f4dd22 |
| bge-reranker-v2-m3-Q4_K_M.gguf | e186a244ed455b4a |

The full 64-character checksums are in the data folder's `SHA256SUMS` files and in `docs/plans/memory-search-compare.md` section 9.

## Files in `raw/`

- `*.report.txt`: the full tables `retrieval_eval.py` printed, per type and per k (1, 3, 5, 8, 10, 30, 50).
- `*.scores.jsonl.gz`: one line per (arm, question) with every score. No dataset text, only question ids (from the MIT dataset) and numbers.
- `*.paired.txt`: the paired comparisons, made by `retrieval_paired.py`.
- `level1-*` = the main arm runs on S and M; `hyb-*` = the FTS5-side comparison (hybrid with FTS5 vs with plain BM25); `original-data-*` = the original release.

## Ideas for the write-up

The honest headline is modest: a small hybrid improves finding all the evidence and the ranking, and costs a 37 MB model and a few milliseconds, but it barely changes whether the first evidence session is found, and it is not shown to improve answers. Points that are interesting on their own: FTS5 is a better lexical half than plain BM25 (stemming and stop words matter in fusion), dense search alone loses on the harder split, a small reranker adds nothing, adding the assistant's text to the index hurts, and the paper's own BM25 table could not be matched from the published scripts.
