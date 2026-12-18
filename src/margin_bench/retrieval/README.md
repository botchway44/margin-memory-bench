# Retrieval benchmark (C-434)

Plan: [docs/plans/memory-search-compare.md](../../../docs/plans/memory-search-compare.md). This package holds code only; small invented fixtures are in `tests/fixtures/`, the saved results in `docs/results/`.

**Data stays out of git.** Download LongMemEval-S (MIT) to a folder outside every checkout; the default is `~/margin-bench-data/longmemeval/`, or set `MARGIN_BENCH_DATA`. Check the files against the `SHA256SUMS` listed in section 9 of the plan before a run. Results go to `docs/results/` as tables; raw run output and embedding caches stay outside the repo.

The FTS5 arms (`r0-*`, `r2-*` with FTS5, `r3-*`, `r4-*`) read Margin's shipped `chatstore.fts_files.FileIndex` from a Margin checkout: set `MARGIN_REPO` or pass `--margin-repo`. Arms that do not use it (`bm25-official`, `r1-*`, `r2-bm25-*`) run without Margin.

    uv run python -m margin_bench.retrieval.evaluate --margin-repo <margin checkout> --per-type 3     a small smoke run
