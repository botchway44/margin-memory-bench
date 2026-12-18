# Retrieval at Margin's own granularity: pages, not sessions

Run on 2026-12-18 (brief 2, priority 3). It redoes the 2026-12-17 comparison (`../retrieval-compare-2026-12-17/`) with the unit Margin really searches. Code: `src/margin_bench/retrieval/turns.py` (arms), `turns_run.py` (runner), `tests/retrieval/test_turns.py` (11 offline tests). Raw scores and reports are in `raw/`.

## The question

The first comparison ranked whole sessions, as the LongMemEval paper does. Margin does not: its notebook stores one **page per user turn** (the person's words in one column, the assistant's reply in the other) and its search returns pages. Does the first result, that hybrid search (FTS5 plus a small embedding model) beats FTS5 alone, still hold when the documents are pages?

## Method

- **Page:** one user turn plus the assistant turns after it, up to the next user turn. Assistant turns that open a session (8% of S sessions do) form a page with an empty user part. Median 247 pages per S question (max 311).
- **Gold page:** a page of a gold session (the paper's definition of gold) in which any turn carries `has_answer`. Median 2 gold pages per question (mean 1.99); no scored question has none.
- **Same questions as before:** the 419 scored ones (abstention and no-user-evidence questions left out, as the paper does), S and M.
- **Two levels from one ranking.** *Pages:* the page ranking scored against the gold pages. *Sessions:* the same ranking collapsed (a session sits where its best page sits; sessions with no page last) and scored against the paper's gold sessions, so it can be set beside the earlier session-level numbers.
- **Arms (all on pages):**

| Arm | What it is |
|---|---|
| FTS5, both columns | Margin's file index as the notebook uses it: user text in `mine` (weighted 3x), the assistant's text in `other`. **This is what ships**, so it is the base for every page-level comparison. |
| FTS5, user column only | The same index with an empty assistant column. |
| Dense, bge-small | Each page's user part cut into passages (at most 900 characters); a page scores its best passage's cosine with the question. |
| Hybrid, depth 50 | Reciprocal rank fusion (k = 60, equal weights) of FTS5-both and dense, each cut to its first 50. |
| Hybrid, depth 8 | The same, each list cut to its first 8 (what the product returns). |

- **Metrics:** recall_any, all-or-nothing recall_all and ndcg_any, k = 1, 3, 5, 8, 10 (the files also hold 30 and 50). k = 8 is what Margin returns. Paired per question; 95% percentile bootstrap, 10,000 resamples, seed 20261217 (`paired.py`, which gained `--merge` and `--only` for this).
- **Models and machine:** bge-small-en-v1.5 Q8_0 through Margin's `llama-server` on CPU, 4 threads; vectors for user parts came from the existing cache. Margin commit `a48b3129` (read for `chatstore.fts_files`).

## Results, k = 8, 419 questions

### Pages (gold = the evidence pages)

| Arm | S any | S all | M any | M all |
|---|---|---|---|---|
| **FTS5, both columns (today)** | 0.907 | 0.704 | 0.800 | 0.544 |
| FTS5, user column only | 0.912 | 0.754 | 0.850 | 0.611 |
| Dense, bge-small (user part) | 0.926 | 0.766 | 0.809 | 0.547 |
| **Hybrid, depth 50** | **0.962** | **0.811** | **0.869** | **0.644** |
| Hybrid, depth 8 | 0.950 | 0.807 | 0.881 | 0.649 |

Paired against FTS5-both (points [95% interval], wins/losses on recall_any):

| Arm | S any | S all | M any | M all |
|---|---|---|---|---|
| FTS5, user only | +0.5 [−2.1, +3.1] 16/14 | +5.0 [+1.4, +8.6] | **+5.0 [+1.9, +8.1]** 34/13 | +6.7 [+3.1, +10.3] |
| Dense | +1.9 [−1.4, +5.5] 31/23 | +6.2 [+1.4, +11.0] | +1.0 [−3.3, +5.3] 44/40 | +0.2 [−5.0, +5.5] |
| **Hybrid, depth 50** | **+5.5 [+2.9, +8.4]** 29/6 | **+10.7 [+7.2, +14.6]** | **+6.9 [+3.3, +10.5]** 44/15 | **+10.0 [+6.2, +14.1]** |
| Hybrid, depth 8 | +4.3 [+1.7, +6.9] 25/7 | +10.3 [+6.7, +14.1] | **+8.1 [+5.3, +11.0]** 38/4 | +10.5 [+6.9, +14.1] |

Other k, recall_any / recall_all, FTS5-both then hybrid depth 50 (S): k=1 0.609/0.165 then 0.601/0.160; k=3 0.807/0.487 then 0.857/0.508; k=5 0.869/0.606 then 0.931/0.709; k=10 0.919/0.752 then 0.967/0.850. (M): k=1 0.504/0.134 then 0.506/0.131; k=3 0.702/0.370 then 0.737/0.372; k=5 0.766/0.473 then 0.823/0.525; k=10 0.807/0.566 then 0.890/0.683. The full tables are in `raw/turns-*-user.report.txt`.

By question type (hybrid depth 50 against FTS5-both, recall_any / recall_all at k = 8; pages):

| Type (n) | S: FTS5 | S: hybrid | M: FTS5 | M: hybrid |
|---|---|---|---|---|
| knowledge-update (72) | 0.93 / 0.72 | 1.00 / 0.94 | 0.89 / 0.64 | 0.97 / 0.81 |
| multi-session (121) | 0.95 / 0.55 | 0.98 / 0.67 | 0.88 / 0.39 | 0.89 / 0.50 |
| single-session-preference (30) | 0.77 / 0.63 | 0.93 / 0.80 | 0.43 / 0.27 | 0.60 / 0.43 |
| single-session-user (64) | 0.92 / 0.92 | 0.98 / 0.98 | 0.80 / 0.80 | 0.92 / 0.92 |
| temporal-reasoning (127) | 0.88 / 0.74 | 0.92 / 0.78 | 0.76 / 0.57 | 0.82 / 0.58 |
| single-session-assistant (5) | 0.80 / 0.80 | 1.00 / 1.00 | 0.80 / 0.80 | 1.00 / 1.00 |

### Sessions (the same rankings collapsed, against the paper's gold)

Base is the earlier session-level FTS5 (`R0 FTS5`, user turns joined, the paper's unit), from `../retrieval-compare-2026-12-17/raw/level1-*.scores.jsonl.gz`.

| Arm | S any | S all | M any | M all |
|---|---|---|---|---|
| Session FTS5 (earlier run) | 0.967 | 0.900 | 0.926 | 0.776 |
| Pages FTS5, both columns, collapsed | 0.971 | 0.871 | 0.874 | 0.690 |
| Pages FTS5, user only, collapsed | 0.964 | 0.893 | 0.914 | 0.747 |
| Pages dense, collapsed | 0.981 | 0.957 | 0.914 | 0.785 |
| Pages hybrid depth 50, collapsed | 0.988 | 0.969 | 0.936 | 0.816 |
| Pages hybrid depth 8, collapsed | 0.983 | 0.950 | 0.921 | 0.804 |

Paired against the session-level FTS5: hybrid depth 50 is +2.1 [+0.7, +3.8] any, +6.9 [+4.3, +9.8] all on S, and +1.0 [−1.2, +3.3] any, +4.1 [+0.5, +7.6] all on M. Pages FTS5 over both columns is worse than session FTS5 on recall_all (S −2.9 [−5.5, −0.2], M −8.6 [−12.2, −5.3]).

## What this says

1. **Hybrid's gain survives, and it is larger at page level.** At k = 8 the hybrid finds an evidence page more often than the shipped FTS5 by 5.5 points on S and 6.9 on M (intervals exclude zero), and finds every evidence page more often by about 10 points on both. The earlier session-level gain was +1.9 and +1.0 on recall_any.
2. **Against the plan's own bar** (+5 points recall_any on a public set), the page-level result meets it on S and M with depth 50 and on M with depth 8 (+8.1); depth 8 on S is +4.3, just under. The plan's second condition, a planted-fact set of our own, still does not exist.
3. **Depth 8 is almost as good as depth 50**, and on M it is higher on recall_any (+8.1 against +6.9; the difference between the two depths was not tested). Cutting each list to the 8 the product returns costs little.
4. **Pages are a harder unit** than sessions: shipped FTS5 finds an evidence page in the top 8 for 90.7% (S) and 80.0% (M) of questions, against 96.7% and 92.6% for a session. On M, FTS5 over both columns is 5 points worse than over the user column alone (+5.0 [+1.9, +8.1] for user-only), the same direction as the session-level finding that adding the assistant's text hurts. The assistant text dilutes the ranking; the hybrid fixes more than that.
5. **The collapsed numbers are a check, not a result.** Collapsed dense equals the earlier session-level dense exactly (S any 0.981, all 0.957; M any 0.914, all 0.785), as it must (the best page's best passage is the session's best passage).
6. **Per type:** the gain is largest where the first run found it: knowledge-update and preference questions. Temporal-reasoning on M moves little on recall_all (0.57 to 0.58).
7. **Embedding the assistant's reply too makes it worse (S only).** Dense over user plus assistant text: recall_any@8 0.862 against 0.907 for FTS5, −4.5 [−8.4, −0.7] (user part only: +1.9). Hybrid depth 50 with it: 0.940, +3.3 [+0.5, +6.2], against +5.5 for the user part; depth 8: 0.936, +2.9 [+0.2, +5.5]. ndcg falls (hybrid −1.1 [−3.7, +1.6]). The same lesson as for FTS5: the assistant's long replies dilute the match. Not run on M (about 4 hours on S alone). Source: `raw/turns-S-both.scores.jsonl.gz`, `raw/turns-S-pages-with-assistant-text.paired.txt`.
8. **But when the answer is in the assistant's reply, the assistant text is what finds it.** The paper leaves out 51 S questions (type single-session-assistant) whose evidence is only on an assistant turn. Scored here (gold = the page flagged on the assistant turn), recall_any@8 = recall_all@8: FTS5 over both columns 0.961; dense on the user part 0.882 (−7.8 [−15.7, −2.0]); dense on user and assistant 1.000 (+3.9 [+0.0, +9.8]); hybrid with the user part 0.882 (−7.8 [−15.7, −2.0]); hybrid with user and assistant 0.961 (+0.0, ndcg +4.9 [+1.8, +8.7]). Only 51 questions, one split. Set beside point 7: hybrid with assistant text costs 2.1 points on the 419 questions whose evidence the user stated and gains 7.9 points on the 51 whose evidence the assistant wrote. Which is the better single choice depends on how often people ask about what the assistant said, which this data cannot tell; weighted by this benchmark's own mix (419 and 51) the user-part hybrid is ahead by about 1 point (0.953 against 0.942, a rough calculation, no interval). Not tested: both vectors per page, or a third ranked list. Source: `raw/turns-S-assistant-questions.*`.

## Limits

- I do not know what Margin's hybrid will embed per page (I did not find the plan text that says). Embedding the user part is my choice, made because it is what the session-level run embedded.
- Gold is "the evidence flag on any turn of the page", my choice; on the 419 paper-scored questions the flag is on a user turn by construction, which is why point 8 scores the 51 others separately.
- A page is a user turn plus the assistant turns that follow. Margin's own page boundaries come from its log (`page` is a turn counter) and can differ for tool-calling chats; LongMemEval has no tool calls.
- One run, one seed for the bootstrap; two machines or models were not compared. Latencies were not measured (other builds ran alongside).
- Retrieval only. As before, nothing here shows that better retrieval improves Margin's answers.

## Repeat it

```
export MARGIN_REPO=<a Margin checkout>      # a48b3129 for these numbers
uv run python -m margin_bench.retrieval.turns_run --split s --arms p-fts-both,p-fts-user,p-dense-user,p-hyb50-user,p-hyb8-user --dump turns-S.jsonl
uv run python -m margin_bench.retrieval.turns_run --split m --arms ...same... --dump turns-M.jsonl
uv run python -m margin_bench.retrieval.paired turns-S.jsonl --base "pages FTS5 (user and" --only "[pages]"
uv run python -m margin_bench.retrieval.paired turns-S.jsonl --merge ../retrieval-compare-2026-12-17/raw/level1-S.scores.jsonl.gz --base "R0 FTS5 (user turns" --only "[sessions]"
```

S took about 2 minutes and M about 20 minutes with the vectors already cached.

## Checks

- 11 offline tests with hand-worked values (page boundaries, opening assistant turn, duplicate sessions, gold, collapse, FTS5 columns, fusion depth). Five planted bugs (collapse without the unseen sessions, gold without the gold-session test, no opening-reply page, a collapse that repeats sessions, a cut assistant text) each turned a test red; the file was restored each time.
- The collapsed dense numbers equal the earlier session-level dense numbers (point 5 above).
- `uv run pytest -q`: see the commit message for the count; ruff and basedpyright are clean on the touched files.
