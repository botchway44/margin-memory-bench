# margin-memory-bench

Benchmarks for the memory of [Margin](https://github.com/botchway44/margin) (a local chat app with notebook search, compaction and a summary tree). This repository holds the measurement code, the analysis and the saved results. It was moved out of Margin's `store/tests` (board line C-434) so the public Margin repository stays free of benchmark code. See `docs/PROVENANCE.md` for where every file came from.

Two benchmarks, both on [LongMemEval](https://github.com/xiaowu0162/LongMemEval):

| Package | What it measures | Needs a model? |
|---|---|---|
| `margin_bench.retrieval` | Retrieval only: given a question and one user's chat sessions, does the search return the session that holds the answer? Arms: Margin's FTS5 file index, the paper's BM25, dense (bge-small, nomic), hybrid (reciprocal rank fusion), reranked (jina). | Embedding and reranker GGUF files in `llama-server` (CPU) for the dense arms; none for FTS5 and BM25 |
| `margin_bench.e2e` | End to end: LongMemEval questions fed through `margin-cli` into a throwaway Margin store, answered by a local chat model, judged by the official LongMemEval judge prompts. Arms: margin (Mode 1 and 2), floor, oracle, paper-oracle, hybrid. Pre-registered paired analysis (exact McNemar, Holm, bootstrap) and tables T1 to T7. | Yes: a chat model, a summary model and a judge, run in `llama-server` |

## Headline result (retrieval, 2026-12-17)

On the LongMemEval-S split (419 scored questions, k = 8), a small hybrid (Margin's FTS5 fused with bge-small) finds all the evidence more often than FTS5 alone: recall_all 0.962 against 0.900 (+6.2 points, 95% interval +3.8 to +8.6, 27 questions won, 1 lost), recall_any 0.986 against 0.967. It costs a 37 MB model and a few milliseconds. On the M split (about 500 sessions per question) the gain is recall_all +4.8 points. A reranker did not help. It is retrieval only: it is not shown to improve answers, which is what the end-to-end benchmark is for. Full tables, method, checksums and every raw score file: [`docs/results/retrieval-compare-2026-12-17/`](docs/results/retrieval-compare-2026-12-17/README.md).

## Layout

```
src/margin_bench/
  margin.py           the only place that touches Margin: MARGIN_REPO, MARGIN_CLI, commit and version
  retrieval/          loaders, ranking arms, scoring, evaluate / paired / probe / crosscheck commands
  e2e/                the adapter (feed, runner, procs), judge/, analysis/, hybrid proxy, reports, subsets
tests/
  retrieval/          41 tests, hand-worked numbers on a 5-question invented file
  e2e/                220 tests with scripted model servers and fixed fake result sets
  fixtures/           the invented fixtures and the golden feed files (committed on purpose)
docs/
  plans/              the three plans, byte for byte (pre-registered before any run)
  results/            saved results: tables, per-question scores, checksums
  PROVENANCE.md       source branch, commit ids per moved path
  margin-side-followup.md   what stays in or leaves Margin's branches
scripts/              check-privacy.sh and the offline test shortcut
```

## Run the offline tests (a clean clone, nothing else)

```
git clone https://github.com/botchway44/margin-memory-bench.git && cd margin-memory-bench
uv sync
uv run pytest
```

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). No Margin checkout, no model, no network, no dataset: 366 tests pass, 18 are skipped with a printed reason (they need Margin or the gated stack). The package has no dependencies beyond the standard library.

## What needs Margin

The benchmark never copies Margin's code. It reads a checkout you point it at.

| Variable | Option | What for |
|---|---|---|
| `MARGIN_REPO` | `--margin-repo` | A clone of `botchway44/margin`. The FTS5 arms import `chatstore.fts_files.FileIndex` from `<MARGIN_REPO>/store/src`. Without it those arms and 6 tests fail or skip with a message that says what to set. |
| `MARGIN_CLI` | `--cli` | The built command line, `<MARGIN_REPO>/ui/apps/margin-cli/dist/bin.js` (`npm run build:all` in that folder). The adapter drives it; the gated stack tests need it. |

Every results file records `margin_repo_commit` (`git -C $MARGIN_REPO rev-parse HEAD`) and `margin_cli_version`; the retrieval command prints both before its tables. Run the Margin-dependent tests:

```
uv run pytest                                                            # 366 passed, 18 skipped (measured on a clean setup: no MARGIN_REPO, no stack)
MARGIN_REPO=~/src/margin uv run pytest                                   # the 6 Margin tests run too: 6 fewer skipped (not measured here)
MARGIN_REPO=~/src/margin MARGIN_CLI=~/src/margin/ui/apps/margin-cli/dist/bin.js \
  LME_E2E_STACK=1 PATH=<node 24>/bin:$PATH uv run pytest tests/e2e/test_stack.py   # the gated scripted-stack tests (also need uv and node)
```

## Replicate the retrieval run

1. Download the data (outside git, see below) to `~/margin-bench-data/longmemeval/` or set `MARGIN_BENCH_DATA`. Check the SHA-256 of each file against `docs/plans/memory-search-compare.md` section 9 and the results README.
2. Get `llama-server` (llama.cpp, build 12774 or later) and the three GGUF models into `~/margin-bench-data/models/`.
3. `export MARGIN_REPO=<margin checkout>` and run the commands in "Replicate" of the results README, for example `uv run python -m margin_bench.retrieval.evaluate --arms r0-user,r2-bge --dump out.jsonl`, then `uv run python -m margin_bench.retrieval.paired out.jsonl`.

The saved `raw/*.scores.jsonl.gz` files rebuild every paired table without any model: `uv run python -m margin_bench.retrieval.paired docs/results/retrieval-compare-2026-12-17/raw/level1-S.scores.jsonl.gz --base "R0 FTS5"`.

## Run the end-to-end adapter

`docs/plans/longmemeval-adapter.md` is the plan; the module docstrings in `src/margin_bench/e2e/` describe each part. In short: `python -m margin_bench.e2e.run --cli $MARGIN_CLI --work <folder outside any git checkout> --questions longmemeval_s_cleaned.json --mode 1 --window 16384 --subset src/margin_bench/e2e/fixtures/subset-36.json`, then `margin_bench.e2e.judge_run` and `margin_bench.e2e.report`. The runner refuses ports 8123, 8124, 6026 and 8888 (the owner's live Margin) refuses a `--work` folder inside a git checkout, and refuses a `--work` path that names the benchmark (margin, bench, lme, pilot, ...: the model reads that path), so use a neutral one such as `~/w/a`.

## Licences and data

- **Code:** MIT (`LICENSE`).
- **LongMemEval:** data and official scripts are MIT. The official judge prompts in `src/margin_bench/e2e/judge/official_evaluate_qa.py.txt` are vendored byte for byte from the authors' `evaluate_qa.py` with its sha256 pinned; keep their notice if you redistribute it.
- **LoCoMo:** non-commercial licence. It is not used here and no LoCoMo data is in this repository.
- **Models:** run from their own downloads, never committed. From the model cards: bge-small-en-v1.5 MIT; nomic-embed-text-v1.5, jina-reranker-v1-tiny-en and bge-reranker-v2-m3 Apache-2.0. The chat, summary and judge models of the end-to-end run have their own licences: check them before redistributing any output.
- **Not in git:** datasets, models (`*.gguf`), embedding caches, raw run folders (results, judged, logs, request dumps). `.gitignore` blocks them; the small fixtures, the golden feed files and the saved score files are allowed on purpose.
