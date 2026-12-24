# Lost in the Middle, retrieval only: does a search care where the gold passage sits?

Run 2026-12-23. Plan, with the primary comparison fixed before the run: `docs/plans/long-context-retrieval.md`. Code: `src/margin_bench/longctx/litm.py`. Every number below is in `tables.md`; `raw/litm.scores.jsonl.gz` holds the gold rank of every arm for every (setting, gold position, question) (ids and ranks only, no passage text), so `uv run python -m margin_bench.longctx.litm --out <this folder> --report` rebuilds the tables with no model. Run facts: `run.json`. Checksums: `SHA256SUMS`.

## Question

Lost in the Middle (Liu et al. 2023, MIT) puts the single gold passage of a NaturalQuestions question at position 0, 4, 9, 14 or 19 among 20 passages; long-window models do worst in the middle. A search has no window, so it should not care. Two things are tested: (1) is the by-position recall flat (a control for this harness, not a finding), and (2) does hybrid search (Margin's FTS5 fused with bge-small) find the gold passage more often than FTS5 alone?

## Method

- Data: the five 20-document files (gold at 0, 4, 9, 14, 19), 2 655 questions each, the same questions in the same order (checked), exactly one `isgold` passage per question, 1.75 answers per question on average. A document is one passage (`title` and `text`, about 100 words, one chunk of at most 900 characters; the few longer ones are cut and score by their best piece).
- Two settings. **Per-question:** the corpus is the question's own 20 passages (as in the paper). **Pooled:** one corpus of all 50 714 distinct passages of the file (duplicates removed by content), so the question must find its gold among all of them.
- Arms: FTS5 (Margin's shipped `FileIndex`, AND of the words else OR, Margin at its main, commit in `run.json`), dense (bge-small-en-v1.5 Q8_0, one CPU-only llama-server), hybrid (reciprocal rank fusion, k = 60, equal weights, first 50 of each). A passage an arm does not return counts as a miss (no padding in file order).
- Metric: recall@k of the gold passage, k = 1, 3, 8 (8 is what Margin returns). Gold is the `isgold` passage; other passages that happen to contain the answer (`hasanswer`) are not gold, so every score here is a floor.
- Statistics: hybrid minus FTS5 in points, 95% percentile bootstrap interval (10 000 resamples, seed 20261217) resampling QUESTIONS as clusters (each question appears at five positions). Wins and losses count question-position pairs.
- Pooled setting: the dense ranking does not depend on file order, so it was scored once and reused for the five files; FTS5 was re-indexed per file in that file's order.

## Results

**Primary (fixed before the run):** pooled index, recall@8, five positions together, 13 275 question-position pairs: FTS5 44.5 percent, hybrid 75.6 percent, **+31.2 points [+29.3, +33.0]**, 4 296 won and 160 lost. Dense alone: 80.1 percent.

| setting | k | FTS5 | dense | hybrid | hybrid - FTS5 |
|---|---|---|---|---|---|
| pooled | 1 | 18.1 | 44.4 | 27.3 | +9.2 [+7.8, +10.5] |
| pooled | 3 | 31.1 | 63.4 | 53.1 | +22.0 [+20.4, +23.8] |
| pooled | 8 | 44.5 | 80.1 | 75.6 | +31.2 [+29.3, +33.0] |
| per-question | 1 | 20.0 | 48.2 | 29.8 | +9.7 [+8.3, +11.1] |
| per-question | 3 | 34.7 | 66.4 | 56.2 | +21.5 [+19.8, +23.2] |
| per-question | 8 | 51.7 | 83.5 | 80.5 | +28.7 [+26.8, +30.7] |

**By gold position (the control):** flat. At k = 8 the five positions differ by at most 0.04 points for FTS5, 0 for dense, 0.08 for hybrid in the pooled setting (per-question: 0.30 FTS5, 0 dense, 0.26 hybrid), far inside the intervals. The only visible slope is hybrid at k = 1 (pooled 28.7 percent at position 0 down to 26.5 percent at position 19; per-question 31.5 to 29.0). That is tie-breaking, not position sensitivity: the fusion orders equal scores by the passage's place in the file, and at rank 1 a tie between the best FTS5 and the best dense passage is common. FTS5 and dense show no slope at all.

## What this shows and does not show

- Shows: the search is immune to where the gold passage sits, which is the contrast with a long window; and on this data hybrid finds the gold passage far more often than FTS5 alone (about +31 points at k = 8 pooled), in both a 20-passage and a 50 000-passage corpus.
- **Dense alone beat the hybrid in every cell** (80.1 against 75.6 percent pooled at k = 8). The NaturalQuestions distractors are the top hits of a neural retriever (Contriever) for the same question, which suits an embedder and misleads a word search; the fusion inherits FTS5's errors. This is the opposite of what the LongMemEval retrieval run found for the hybrid. Nothing was tuned.
- Does not show: any answer quality; any effect on a chat model's reading of a long prompt (the paper's result); or how Margin's search performs on a person's chats. The data is short Wikipedia passages with hard negatives, not conversations. Attribution: NaturalQuestions and Wikipedia text are CC BY-SA; no passage text is in this repository.

## Runtimes (Apple M5 Pro, 48 GB, CPU only for the embedder, other jobs running alongside)

Embedding the 50 714 passages with bge-small (8 threads): 493 s (about a third of it was cached from an interrupted earlier start, so the first uncached rate was about 40 passages per second). Per-question setting, five files: 204 s. Pooled setting (one dense scoring pass of 2 655 queries over 50 714 passages, about 0.24 s per query, plus five FTS5 indexes): 782 s. Tables (bootstrap) a few minutes. Total about 25 minutes.

## Replicate

Needs the data (outside git, `MARGIN_BENCH_DATA`, default `~/margin-bench-data/lost-in-the-middle/`, from `nelson-liu/lost-in-the-middle`), a Margin checkout (`MARGIN_REPO`) and `llama-server`: `uv run python -m margin_bench.longctx.litm --out docs/results/litm-retrieval-2026-12-23`.
