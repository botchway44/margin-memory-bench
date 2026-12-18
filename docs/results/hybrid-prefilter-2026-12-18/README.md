# The sign-code prefilter against exact search (C-445 S6 (e))

Run on 2026-12-18. Plan: `hybrid-search.md` section 2.1 ("above 5,000 pieces in scope: sign-code prefilter, then exact rescore of the best 1,000; approximate and not benchmarked") and section 4 ("the retrieval benchmark on M with the prefilter forced on, against exact"). The plan's bar: a loss of less than 1 point. Code: `src/margin_bench/retrieval/turns_prefilter.py` (the arm), `turns_run.py` (arm names ending `-pf`), `tests/retrieval/test_prefilter.py`. Raw scores and reports are in `raw/`.

## The question

Margin's store ranks messages and pages by exact cosine while fewer than 5,000 pieces are in scope. Above that it ranks every piece by the Hamming distance between sign codes (bit i set when component i of the normalised vector is above 0), keeps the closest 1,000 pieces, and scores only those exactly (`chatstore.hybrid_vectors.VectorIndex._rescore_rows`). Does that approximation lose retrieval quality?

## Method

- **The arm** `PagePrefilterDenseArm` does what the product does, over a question's pages: sign code of the query, Hamming distance to every piece (a tie goes to the piece stored first, as `coded.sort()` on `(distance, rowid)` does), keep the closest `keep`, exact cosine on those, a page scores its best kept piece. A page with no kept piece sits after the scored ones in page order (in the product it is absent from the dense list; the benchmark's rankings are complete lists, which changes nothing at k = 8 while 8 or more pages have a kept piece).
- **Numbers are Margin's, read from its code, not invented:** `keep` = 1000 and `threshold` = 5000 come from `chatstore.hybrid_vectors.Prefilter()` (`margin_prefilter()` imports it; a test checks the defaults and that `sign_bits` equals Margin's `sign_code`). Margin commit `95dfc58d` (origin/feature/hybrid-search-index, read only).
- **Forced on:** `threshold = 0`, so the prefilter is used for every question. Arms `p-dense-user-pf`, `p-hyb8-user-pf` (the dense side prefiltered, hybrid depth 8 = what the product returns) beside the exact `p-dense-user`, `p-hyb8-user`. The hybrid is Margin's FTS5 over both columns fused with the dense list by RRF, as in `retrieval-turn-level-2026-12-18`.
- **Same questions, same scoring** as the turn-level study: the 419 scored questions, gold = evidence pages, recall_any and recall_all at k = 8, paired per question, 95% percentile bootstrap (10,000 resamples, seed 20261217, `margin_bench.retrieval.paired`).
- **Vectors:** bge-small-en-v1.5 Q8_0 through llama-server on CPU, 4 threads, read from the existing vector cache. The exact arms reproduce the turn-level study exactly (dense user part M 0.809 / 0.547, hybrid depth 8 M 0.881 / 0.649; dense user and assistant S 0.862 / 0.613, hybrid depth 8 S 0.936 / 0.754), which checks that nothing else changed.

## What text, and why two runs

The product embeds the person's words plus the answers per page. The cached vectors for that text exist only for S (it took about 4 hours to make them). On M they do not, and making them would take about ten times as long, so the check was run twice:

| Run | Text | Pieces per question | Prefilter at keep 1000 |
|---|---|---|---|
| **M, user part** | the person's words only (cached) | 2,373 to 2,715, median 2,541 | **real**: keeps about 40% of the pieces |
| S, user and assistant | the person's words plus the answers (the product's text; the benchmark's `both`) | 622 to 714, median 666 | **null**: 1000 is more than the pieces there are, so the prefilter keeps every piece and cannot differ from exact |

So **the M run is the one that tests the approximation**; the S run only confirms that the code path with the product's text gives the exact answer when keep exceeds the pieces. Embedding assistant text on M was not done. Also: no M question reaches the product's own threshold (5,000 pieces; the largest has 2,715), so on this benchmark the product would never use the prefilter. Forcing it is the stress test the plan asked for.

## Results, k = 8, 419 questions (pages)

recall_any / recall_all. The differences are prefilter minus exact, in points, with the 95% interval and wins/losses on recall_any.

### M, user part, keep 1000 (Margin's value; forced on, about 40% of pieces kept)

| Arm | Exact | Prefilter | Difference any | Difference all |
|---|---|---|---|---|
| Dense | 0.809 / 0.547 | 0.809 / 0.547 | +0.0 [+0.0, +0.0] 0/0 | +0.0 [+0.0, +0.0] |
| Hybrid depth 8 | 0.881 / 0.649 | 0.881 / 0.649 | +0.0 [+0.0, +0.0] 0/0 | +0.0 [+0.0, +0.0] |

All of recall_any, recall_all and ndcg at k = 8 are identical question by question (0 wins, 0 losses). Every k column of the page-level tables (1 to 50) is identical for both arms; only the page rankings collapsed to sessions differ, and only at k = 50 (dense recall_all 0.955 exact, 0.952 prefiltered).

### M, user part, a smaller keep (extra, not asked for: the product's own ratio at its threshold is 1000 of 5,000 = 20%)

| Keep (share of about 2,540 pieces) | Dense any / all | Hybrid any / all | Dense difference all | Hybrid difference all |
|---|---|---|---|---|
| 500 (20%) | 0.809 / 0.547 | 0.881 / 0.649 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| 250 (10%) | 0.809 / 0.549 | 0.881 / 0.652 | +0.2 [-0.5, +1.2] 2/1 | +0.2 [+0.0, +0.7] 1/0 |

recall_any is unchanged at both (0 wins, 0 losses). Deep k moves a little at keep 500 (dense recall_all@30 0.754 against 0.757, @50 0.816 against 0.821); k = 8 does not. The only movements are recall_all, two questions better and one worse for dense at keep 250 and one better for hybrid, which is noise-sized and upwards, not a loss.

### S, user and assistant text, keep 1000 (null check)

| Arm | Exact | Prefilter | Difference |
|---|---|---|---|
| Dense | 0.862 / 0.613 | 0.862 / 0.613 | +0.0 / +0.0, 0/0 |
| Hybrid depth 8 | 0.936 / 0.754 | 0.936 / 0.754 | +0.0 / +0.0, 0/0 |

## Verdict

**The plan's bar holds: the loss is 0.0 points on recall_any and on recall_all at k = 8** (interval [+0.0, +0.0], no question moved), for dense and for the fused hybrid, with the prefilter forced on at Margin's own keep of 1000. Even at a keep of 250 (10% of the pieces) there is no loss on recall_any and the recall_all difference is +0.2 [-0.5, +1.2], inside the bar. The 5,000 and 1,000 can stay.

## Limits (read these before relying on the number)

- **The M text is the person's words only**, not the text the product embeds. Words plus answers makes pieces longer and more numerous (about 2.6 times on S: 666 against 255 pieces); an answer-heavy piece set could behave differently under sign codes. The S run with the product text cannot show it, because keep exceeds the piece count there. Embedding M with assistant text (several hours of CPU) is the way to close this; not done.
- **The scale is one question's haystack (about 2,500 pieces), not a workspace.** The prefilter matters from 5,000 pieces up, and a heavy workspace could hold 50,000 to 100,000. This test kept 40%, 20% and 10% of 2,500 pieces; at 100,000 pieces a keep of 1,000 is 1%. Margin's own ratio at its threshold (20%) is covered; the 1% case is not. A real workspace also has messages from many chats, whose neighbours are less alike than a haystack's sessions.
- **One query per question, one dense model (bge-small Q8_0), one run.** The Hamming tie order follows page order here and `rowid` in the store; they can differ for ties, which are rare for 384-bit codes.
- **Retrieval only,** as before: nothing here shows better answers.
- The product keeps pieces by `rowid` order on ties and then ranks documents by `(conv, ts, key)` on equal cosines; the benchmark ranks equal cosines by page position. Equal cosines are not expected between distinct pieces.
- The `paired` files cut arm names at 60 characters; the order of the lines is the order of the arms listed in the commands below.

## Repeat it

```
export MARGIN_REPO=<a Margin checkout at 95dfc58d, read only>
# M, user part: exact and prefiltered (keep 1000 = Margin's, threshold forced to 0), dense and hybrid depth 8; about 2 hours on a busy machine
uv run python -m margin_bench.retrieval.turns_run --split m --threads 4 --arms p-dense-user,p-dense-user-pf,p-hyb8-user,p-hyb8-user-pf --dump M-user.jsonl
# the smaller keeps
uv run python -m margin_bench.retrieval.turns_run --split m --threads 4 --arms p-dense-user-pf500,p-dense-user-pf250,p-hyb8-user-pf500,p-hyb8-user-pf250 --dump M-small.jsonl
# S, the product's text (needs the S vectors for user plus assistant text, cached by the turn-level study)
uv run python -m margin_bench.retrieval.turns_run --split s --threads 4 --arms p-dense-both,p-dense-both-pf,p-hyb8-both,p-hyb8-both-pf --dump S-both.jsonl
uv run python -m margin_bench.retrieval.paired M-user.jsonl --base "pages dense (bge-small, user part) [pages]" --only "[pages]"
uv run python -m margin_bench.retrieval.paired M-small.jsonl --merge M-user.jsonl --base "pages dense (bge-small, user part) [pages]" --only "[pages]"
```

Piece counts per question: `cut(text, 900)` summed over the question's pages (M user part: min 2,373, median 2,541, max 2,715; S user part: median 255; S both: median 666).

## Checks

- `tests/retrieval/test_prefilter.py`: hand-worked four-page example (Hamming 1, 0, 1, 1 against a query with sign code 0b11; exact order 1, 2, 0, 3, prefiltered at keep 2 order 1, 0, 2, 3); threshold boundary (a count equal to the threshold stays exact); keep at or above the piece count equals the exact arm; best kept piece of a two-piece page; the arm-name suffix; and (needs Margin) the sign code and the 5,000 / 1,000 defaults equal Margin's own.
- Three planted bugs each turned a test red and the file was restored: keep + 1, a threshold compared with `<` instead of `<=`, and a sign bit set for x >= 0.
