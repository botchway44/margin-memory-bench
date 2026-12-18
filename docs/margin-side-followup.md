# What to do in Margin after this move

Written for the coordinator; nothing here has been done in Margin. All line numbers are from `feature/lme-e2e-integration` at `53940c9b` (`git diff origin/main...origin/feature/lme-e2e-integration`), which is `feature/retrieval-bench` plus the lme-e2e slices. Margin's `main` is at `185ea056` for these files.

## Keep in Margin: one small PR for the `search_hit` change (commit `427a5fea`, 2026-12-17, C-434 / C-174)

It belongs to Margin's own compaction eval (`store/tests/memeval/`), not to the benchmark. It is on `feature/retrieval-bench` and every branch cut from it. Cut a fresh branch from `develop`/`main`, cherry-pick `427a5fea`, and drop the noise (below). The change:

| File | Lines (integration branch) | Change |
|---|---|---|
| `store/tests/memeval/scoring.py` | 41-45 new function `holds_answer(item, text)` (`re.search(item.expect, text, FLAGS)`); 69-70 two `Trace` fields `search_calls`, `search_hits` (default 0); 111-112 `summarise_runs` adds `search.calls` and `search.hits` | keep |
| `store/tests/memeval/runner.py` | 23 import `holds_answer`; 125 `searches = hits = 0`; 142-147 in `ask`: run the tool, and for `notebook_search` count the call and whether the result holds the answer; 147 `Trace(..., searches, hits)` | keep |
| `store/tests/memeval/report.py` | 19 `trace_record` writes `searches` and `search_hits`; 44 `traces_of` reads them with `.get(..., 0)` (old rows still load); 53 table header `search calls (with the answer)`; 65 the cell `calls (hits)` | keep |
| `store/tests/test_memory_eval_long.py` | new tests at the end: `test_a_search_call_is_recorded_with_whether_its_result_held_the_right_value` and `test_old_result_rows_without_search_counts_still_load` (lines 267-290 on the integration branch, about 26 added lines) | keep |

**Leave out of that PR (accidental formatter noise that shows in `git diff origin/main...`; check the cherry-pick for it and revert it by hand):** in `report.py` the removal of `# noqa: E731` on the `m = lambda ...` line (line 74), and in `test_memory_eval_long.py` the import re-sorting at the top (lines 10-16: the blank line removed after `import pytest`, and `from memeval import tokens` merged into the `report, runner, scoring, tokens` line). Restore both exactly as on `main`.

## Remove from Margin's branches (now in this repository)

On `feature/retrieval-bench`, `feature/lme-e2e-s1`, `-s2-judge`, `-s3-analysis`, `-s3b-judge-run`, `-s4-hybrid` and `feature/lme-e2e-integration`. None of them has been merged into `main`/`develop`; do not merge them. Prefer deleting the branches once the `search_hit` PR is cut and this repository is pushed. If a branch must stay, the paths to delete are:

- `store/tests/retbench/` (including `fixtures/lme_tiny.json`)
- `store/tests/retrieval_eval.py`, `retrieval_paired.py`, `retrieval_probe.py`, `retrieval_crosscheck.py`
- `store/tests/test_retbench.py`, `store/tests/test_retbench_models.py`
- `store/tests/lme_e2e/` (the whole folder: package, `judge/`, `analysis/`, `fixtures/`, `tests/`)
- `docs/evals/retrieval-compare-2026-12-17/`
- `docs/plans/memory-search-compare.md` (on Margin's `main` already, from #889: decide whether to leave a one-line pointer to this repository instead of the text), `docs/plans/memory-e2e-longmemeval.md`, `docs/plans/longmemeval-adapter.md`
- the benchmark block of `.gitignore` (the 7 added lines starting `# retrieval benchmark (C-434)`: `longmemeval*.json`, `locomo*.json`, `store/tests/retbench/cache/`, `store/tests/retbench/raw/`, `!store/tests/lme_e2e/fixtures/golden/**/*.jsonl`). Keeping `longmemeval*.json` and `locomo*.json` is harmless and still stops a stray dataset being committed; the three path lines are dead once the folders go.

Margin's `main` has none of the code above except `docs/plans/memory-search-compare.md`; check with `git ls-tree -r origin/main --name-only | grep -E 'retbench|lme_e2e|retrieval_|longmemeval|retrieval-compare'`.

## Keep in Margin unchanged

`store/tests/memeval/` apart from the `search_hit` change, `store/src/chatstore/fts_files.py` and the rest of the store (this repository reads them from a checkout), `margin-cli`. The benchmark depends on `chatstore.fts_files.FileIndex` keeping its `rebuild(scope, rows, stamp=...)` and `search(query, scope, limit)` signatures and on the `margin-cli` verbs `stack`, `seed`, `ingest`, `ask` (the adapter's plan, section 2a, lists the flags). A change to either should be checked against this repository's tests (`MARGIN_REPO=<checkout> uv run pytest`).

## History note

Margin's history keeps the original commits for as long as the old branches exist. If the owner wants them gone from a public repository, delete the branches on GitHub and ask GitHub support to garbage-collect unreachable objects; deleting a branch alone leaves the commits fetchable by hash.
