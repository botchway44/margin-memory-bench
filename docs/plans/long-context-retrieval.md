# Long-context retrieval benchmarks: Lost in the Middle and NoLiMa (pre-registration)

Written 2026-12-23, before any full run. Retrieval only: no chat model. Code: `src/margin_bench/longctx/`.

## Questions

1. **Lost in the Middle (LitM)** puts the single gold passage at position 0, 4, 9, 14 or 19 of 20. A long window is known to lose the middle. Does a search care where the passage was? It should not, so by-position recall is a control for the harness, not a finding. The real question on this data: does hybrid (Margin's FTS5 fused with bge-small) find the gold passage more often than FTS5 alone, in a small corpus (the question's own 20 passages) and in a big one (all passages of all questions pooled, about 50 000)?
2. **NoLiMa** hides a needle that shares almost no words with the question (for example a statement that a person lives next to a landmark, against a question about the city that landmark is in) in a book, at a context length and a depth. Can the search still return the chunk that holds the needle? FTS5 is expected to be near zero; the question is how much of that hybrid recovers.

## Fixed before the run

- Arms: FTS5 (Margin's `FileIndex`, read from a Margin checkout at its main), dense (bge-small-en-v1.5 Q8_0, CPU, one llama-server), hybrid = reciprocal rank fusion (k = 60, equal weights) of the first 50 of each. A document an arm does not return is a miss (no padding in corpus order).
- Metric: recall@k, k = 1, 3, 8 (8 is what Margin returns). One gold document (LitM: the `isgold` passage; NoLiMa: the chunk holding the needle).
- **Primary comparison, LitM:** hybrid against FTS5, recall@8, pooled index, the five gold positions taken together. No other cell is the headline; every other cell is reported and labelled secondary.
- **Primary comparison, NoLiMa:** hybrid against FTS5, recall@8, all lengths and depths together (lengths 1K to 32K tokens). Secondary: each length, each depth, one-hop against two-hop.
- Statistics: paired difference hybrid minus FTS5 in points, 95% percentile bootstrap interval, 10 000 resamples, seed 20261217, resampling CLUSTERS (LitM: the question, which is asked at five positions; NoLiMa: the needle-question pair, which is placed at several depths and lengths). Wins and losses are counted per unit.
- LitM by-position tables: expected flat. Any spread is tie-breaking (equal scores are ordered by the passage's place in the file), not a position effect.
- Nothing is tuned: k, depth 50, chunk sizes and the seed were set here. If a harness bug shows (for example a position effect that is not a tie), it is fixed and the whole run repeated; the first run is kept and reported.

## NoLiMa design

- Haystack: the five short books of the NoLiMa release (`rand_shuffle`), whitespace-normalised. A context of L tokens is the first 4 x L characters of a book (4 characters per token is an approximation; the real tokenizer is not run). Lengths 1K, 2K, 4K, 8K, 16K, 32K tokens.
- Chunks: 900 characters, cut at spaces (the same cutter as the LongMemEval passages). One chunk is one document.
- Needle: the needle template of the needle set, with `{CHAR}` and `{1}`.. filled from the test's `input_args` and a character of the set. It is inserted inside the chunk that covers the depth, at a word boundary; the other chunks are unchanged. The gold document is that chunk. (NoLiMa inserts at a sentence or paragraph boundary of the full text; ours keeps the chunk boundaries fixed so the other chunks are shared between depths.)
- Depths: 0, 10, ... 100 percent of the context.
- Queries: every question template of the needle (one-hop, two-hop) filled with the same `input_args`. The pair (template, test, question) is the cluster.
- A pair is assigned a book and a character by its index, so every run builds the same placements.
- Only needle_set.json is used (not the distractor, hard, CoT or multiple-choice variants).

## What this will not show

Finding the needle is necessary, not sufficient: the model must still make the inference. It says nothing about a model's own long-window behaviour, and the recall of a search on an unpadded haystack is not the recall of an agent that decides when to search.
