# Plans

The three plans are copied byte for byte from Margin's `docs/plans/` (checksums in git history of this repository's first docs commit; sources in `../PROVENANCE.md`). They were written before any run and are the pre-registration of the pass bar and the analysis rule, so their text was not edited for the move. Paths inside them refer to where the code lived then:

| In the plans | Now |
|---|---|
| `store/tests/retbench/` | `src/margin_bench/retrieval/` |
| `store/tests/retrieval_eval.py`, `retrieval_paired.py`, `retrieval_probe.py`, `retrieval_crosscheck.py` | `src/margin_bench/retrieval/{evaluate,paired,probe,crosscheck}.py` |
| `store/tests/lme_e2e/` (and `python -m lme_e2e.<x>` from `store/tests`) | `src/margin_bench/e2e/` (`python -m margin_bench.e2e.<x>`) |
| `store/tests/lme_e2e/tests/` | `tests/e2e/` |
| `store/tests/lme_e2e/fixtures/golden`, `lme_order.json` | `tests/fixtures/e2e/` |
| `store/tests/lme_e2e/fixtures/subset-*.json` | `src/margin_bench/e2e/fixtures/` |
| `store/tests/memeval/` | stays in Margin (its own compaction eval) |
| `docs/evals/retrieval-compare-2026-12-17/` | `docs/results/retrieval-compare-2026-12-17/` |
| `margin-cli`, `chatstore` | Margin's code, read from `MARGIN_REPO` / `MARGIN_CLI` |
