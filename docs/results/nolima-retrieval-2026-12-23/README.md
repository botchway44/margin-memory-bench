# NoLiMa, retrieval only: can a search return the chunk that holds the needle?

**Licence: do not redistribute data; publication of scores undecided.** NoLiMa's data is released under the Adobe Research Licence (noncommercial research only). This folder holds code-derived aggregate tables only: no needle text, no haystack text, no chunks and no per-placement scores. Those stay in the data folder outside git. Whether these scores may appear in a published article is an open decision for the owner (the licence text does not clearly cover publishing scores).

Run 2026-12-23. Plan, written before the run: `docs/plans/long-context-retrieval.md`. Code: `src/margin_bench/longctx/nolima.py`. Tables: `tables.md` (every number below comes from it). Run facts: `run.json`. Checksums: `SHA256SUMS`.

## Question

NoLiMa hides a needle that shares almost no words with its question ("Actually, Yuki lives next to the Semper Opera House." against "Which character has been to Dresden?") inside a long book. Margin's search is word-based (SQLite FTS5). Does adding a small meaning-based search (bge-small, fused by reciprocal rank fusion) get the needle's chunk back?

## Method

- 58 needle-question pairs: every (template, test, question) of the standard `needle_set.json` (10 templates; one-hop and two-hop questions, and a second two-hop question for one template).
- Haystack: the five short books of the release. A context of L tokens is the first 4 x L characters of a book (4 characters per token is an approximation; no tokenizer was run). L = 1K, 2K, 4K, 8K, 16K, 32K.
- Chunks: 900 characters, cut at spaces. A chunk is a document. The needle is inserted at a word boundary inside the chunk that covers the depth (0, 10, ... 100 percent); the other chunks are untouched. The gold document is that chunk. (NoLiMa inserts at a sentence boundary of the whole text; ours keeps the chunk boundaries fixed so chunks are shared between depths.)
- Query: the question text. A pair is assigned its book and its character by its index.
- 58 pairs x 6 lengths x 11 depths = 3 828 placements.
- Arms: FTS5 (Margin's `FileIndex`, Margin at its main), dense (bge-small-en-v1.5 Q8_0, CPU), hybrid (reciprocal rank fusion, k = 60, first 50 of each). A document an arm does not return is a miss.
- Statistics: hybrid minus FTS5 in points, 95% percentile bootstrap interval (10 000 resamples, seed 20261217), resampling the 58 pairs as clusters (a pair is placed at 66 lengths and depths, so those units are not independent). Wins and losses count placements.

## Results (the primary comparison was fixed before the run)

Primary, recall@8, all 3 828 placements: FTS5 11.5 percent, hybrid 50.2 percent, **+38.7 points [+35.2, +42.7]**, 1 504 placements won and 21 lost. Dense alone: 57.6 percent.

By context length, recall@8 (FTS5 / dense / hybrid, hybrid minus FTS5):

| tokens | FTS5 | dense | hybrid | hybrid - FTS5 |
|---|---|---|---|---|
| 1K | 16.6 | 100.0 | 100.0 | +83.4 [+79.9, +86.8] |
| 2K | 18.8 | 93.7 | 92.3 | +73.5 [+69.4, +77.9] |
| 4K | 17.2 | 64.7 | 57.1 | +39.8 [+33.1, +46.7] |
| 8K | 9.4 | 42.3 | 27.9 | +18.5 [+12.7, +24.9] |
| 16K | 5.8 | 29.0 | 16.3 | +10.5 [+5.6, +15.8] |
| 32K | 1.1 | 15.7 | 7.8 | +6.7 [+4.4, +9.2] |

Read this with care: at 1K a context is about 5 chunks, so recall@8 returns almost all of it and dense scores 100 percent by construction. From 4K up (the first length with more than 8 chunks) hybrid is +18.9 points over FTS5 [+14.8, +23.5].

Other cuts (all in `tables.md`): recall@1 and @3 by length; by depth (no trend: recall@8 for hybrid ranges 42 to 60 percent over the eleven depths with no consistent shape, and each depth cell has n = 348 from only 58 clusters); by hop (one-hop 11.9 / 50.8, two-hop 10.3 / 51.6, second two-hop question of one template 13.1 / 42.9); by reasoning type (commonsense 5.2 / 64.2, world knowledge 13.9 / 44.9).

## What this shows and does not show

- It shows that when the needle shares no words with the question, FTS5 almost never returns its chunk (11.5 percent at k = 8 overall, 1.1 percent at 32K) and a small embedder recovers a large part of it at short and medium length, with a loss that grows with the haystack: hybrid at 32K tokens returns the needle chunk 7.8 percent of the time at k = 8.
- **Dense alone beat the hybrid at every length from 2K up (they tie at 1K).** Fusion with FTS5 pulled the hybrid below the dense arm (50.2 against 57.6 percent overall, hybrid minus dense about -7 points). Hybrid beats FTS5 here because FTS5 is the weak half. This is the opposite of the LongMemEval result (where hybrid was best), and the reason is that on NoLiMa the word search contributes noise, not signal. A weighted fusion or a smaller depth for FTS5 might fix it; nothing was tuned, per the plan.
- It does not show that a model would answer correctly: finding the needle chunk is necessary, not sufficient (the model still has to make the inference). The 4-characters-per-token length and the chunk-local needle placement differ from NoLiMa's own harness, so these lengths are not NoLiMa's published context lengths. The needle's chunk is about 60 to 150 characters longer than the others (it holds the needle), which can slightly favour or hurt the embedder; this was not controlled. No distractor, hard or CoT variant was run, and only the five short books (about 100K tokens each) were used; books.tar.gz was not downloaded.
- Margin's real use is a person's chats, not novels: do not read this as the recall of the product.

## Runtimes (Apple M5 Pro, 48 GB, CPU only for the embedder, other jobs running alongside)

The whole run took 315 s: one bge-small llama-server with 4 threads, 3 828 placements, each embedding only the one chunk that changed (the rest came from a cache keyed by text).

## Replicate

Needs the data (kept outside git, in `MARGIN_BENCH_DATA`, default `~/margin-bench-data/nolima/`, from the Hugging Face dataset `amodaresi/NoLiMa`), a Margin checkout (`MARGIN_REPO`) and `llama-server`. `uv run python -m margin_bench.longctx.nolima --out docs/results/nolima-retrieval-2026-12-23`. The per-placement scores are written to `<data folder>/results-nolima/`; `--report` rebuilds `tables.md` from them.
