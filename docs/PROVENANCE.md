# Provenance

Everything here was copied (not history-rewritten: `git filter-repo` was not available) from the Margin repository, `botchway44/margin`, on 2026-12-18.

- **Source branch:** `feature/lme-e2e-integration`, tip `53940c9b` ("lme_e2e: ruff fixes after merging the hybrid arm and the batch judge (C-434)"). It contains `feature/retrieval-bench` and the slice branches `feature/lme-e2e-s1`, `-s2-judge`, `-s3-analysis`, `-s3b-judge-run`, `-s4-hybrid`.
- **Base:** `main` of Margin at `185ea056` (the plan "compare FTS5 with hybrid search and reranking", #889). The commit range moved is `185ea056..53940c9b` (about 40 commits, all board line C-434).
- **Rewrites:** imports only. `retbench` -> `margin_bench.retrieval`, `lme_e2e` -> `margin_bench.e2e`, `retrieval_eval.py` -> `margin_bench/retrieval/evaluate.py` (`retrieval_paired`, `_probe`, `_crosscheck` -> `paired`, `probe`, `crosscheck`), `memeval.scripted` -> `margin_bench.e2e.scripted`, doc paths, and the Margin dependency (`margin.py`, below). The three plans and `raw/` are byte for byte.
- **Not moved:** `store/tests/memeval/` (Margin's own compaction eval) stays in Margin; see `margin-side-followup.md`.

## Source commit ids per moved path (oldest first)

| Source path (in Margin) | Now | Commits |
|---|---|---|
| `store/tests/retbench/` (+ `fixtures/lme_tiny.json`) | `src/margin_bench/retrieval/`, `tests/fixtures/lme_tiny.json` | feed8be0 7f6d7ee6 f65a38b1 9f24c906 0e603d12 251f4578 f48aa0bc 6e7d7eed 3512ffbe |
| `store/tests/retrieval_eval.py` | `src/margin_bench/retrieval/evaluate.py` | f65a38b1 9f24c906 0e603d12 9e79e332 41bfd1ad 6e7d7eed |
| `store/tests/retrieval_paired.py` | `.../retrieval/paired.py` | b01239a8 |
| `store/tests/retrieval_probe.py` | `.../retrieval/probe.py` | f48aa0bc |
| `store/tests/retrieval_crosscheck.py` | `.../retrieval/crosscheck.py` | b01239a8 6db22cce |
| `store/tests/test_retbench.py` | `tests/retrieval/test_retbench.py` | 7f6d7ee6 f65a38b1 9f24c906 0e603d12 |
| `store/tests/test_retbench_models.py` | `tests/retrieval/test_retbench_models.py` | 251f4578 f48aa0bc 6e7d7eed |
| `store/tests/lme_e2e/` (everything: package, `judge/`, `analysis/`, `fixtures/`, `tests/`) | `src/margin_bench/e2e/`, `tests/e2e/`, `tests/fixtures/e2e/` | 4f48d569 339d20b7 39738f38 42b73ddf 960d8c01 d57cd20a babf0c55 263aed79 31c79813 9c1bc991 e9dc2a0a 7aeb870f 04d4b6d8 0df10d64 d5891281 8c7f985f b34163d4 a37b4881 33d9b373 3eddfb4b 3512ffbe 359ae0ec 1f48e55f 53940c9b |
| `docs/evals/retrieval-compare-2026-12-17/` (README, `raw/`) | `docs/results/retrieval-compare-2026-12-17/` | b01239a8 |
| `docs/plans/memory-search-compare.md` | `docs/plans/` | 185ea056 |
| `docs/plans/memory-e2e-longmemeval.md` | `docs/plans/` | c9258392 |
| `docs/plans/longmemeval-adapter.md` | `docs/plans/` | f2bb61c0 |
| `store/tests/memeval/scripted.py` (a 96-line standard-library file) | `src/margin_bench/e2e/scripted.py`, vendored so offline tests need no Margin | 2ae635f8 43c08eb3 099e55b8 251f4578 6db22cce (unchanged on the source branch against Margin `main`) |

Commit groups in this repository, with the source commits each carries, are named in each commit message. `store/tests/lme_e2e/fixtures/golden` and `lme_order.json` are now `tests/fixtures/e2e/`; the two `subset-*.json` files are package data in `src/margin_bench/e2e/fixtures/` (the report reads them).

## Changes beyond imports

- `src/margin_bench/margin.py` (new): `MARGIN_REPO` / `MARGIN_CLI`, a clear `MarginMissing` message, and the provenance (`margin_repo_commit`, `margin_cli_version`) that `e2e.run` stores in every result file's `versions` and `retrieval.evaluate` prints before its tables.
- `retrieval/arms.py`: `Fts5Arm` loads Margin's `FileIndex` lazily through `margin.file_index`, instead of a top-level `from chatstore.fts_files import FileIndex`.
- `e2e/run.py`: `--cli` defaults to `$MARGIN_CLI`; `--repo` also answers to `--margin-repo` and defaults to `$MARGIN_REPO`.
- `e2e/testing.py`, `e2e/servers.py`, the tests: fixture and working-directory paths follow the new layout.
- `tests/conftest.py`: `@pytest.mark.needs_margin` tests skip with a reason when `MARGIN_REPO` is unset. Six tests carry it (five used `Fts5Arm`, one imports Margin's notebook code).
- `scripted.py`: `log_message` signature and `Self` return type adjusted for basedpyright; behaviour unchanged.
- Import order fixed by `ruff --fix`; no `ruff format` was run (the source used long lines).
