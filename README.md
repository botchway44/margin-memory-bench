# margin-memory-bench

Replicable benchmarks of the memory in [Margin](https://github.com/botchway44/margin), a local chat app with notebook search, compaction and a summary tree. Both run on [LongMemEval](https://github.com/xiaowu0162/LongMemEval).

**Status:** retrieval benchmark done; end-to-end benchmark built and piloted, full runs still to come.

## Headline result (retrieval, 2026-12-17)

On LongMemEval-S (419 scored questions, top 8), a small hybrid search (Margin's FTS5 fused with the 37 MB bge-small embedder) finds all the evidence more often than FTS5 alone:

| | FTS5 alone | Hybrid | Change |
|---|---|---|---|
| Found all evidence | 0.900 | 0.962 | +6.2 points (95% interval +3.8 to +8.6; 27 questions won, 1 lost) |
| Found any evidence | 0.967 | 0.986 | +1.9 points |

On the larger M split (about 500 sessions per question) the gain is +4.8 points. A reranker did not help. This measures retrieval only, not answer quality, which is what the end-to-end benchmark is for. Tables, method, checksums and raw scores: [`docs/results/retrieval-compare-2026-12-17/`](docs/results/retrieval-compare-2026-12-17/README.md).

## The two benchmarks

| Package | Measures | Needs |
|---|---|---|
| `margin_bench.retrieval` | Does the search return the session that holds the answer? Arms: FTS5, BM25, dense (bge-small, nomic), hybrid, reranked | `llama-server` (CPU) with embedding and reranker GGUF files for the dense arms only |
| `margin_bench.e2e` | Questions go through `margin-cli` into a throwaway store, a local model answers, the official LongMemEval judge scores. Paired analysis (McNemar, Holm, bootstrap) | `llama-server` with a chat, a summary and a judge model |

## Machine

MacBook Pro (Mac17,8), Apple M5 Pro: 18 CPU cores (6 super + 12 performance), 20 GPU cores, 48 GB unified memory, macOS 27.3. Python 3.12, `llama-server` build 12774. Other work shared the machine during some runs, so timings are indicative; the retrieval scores do not depend on speed.

## Try it (offline, 2 minutes)

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). No model, no dataset, no network.

```
git clone https://github.com/botchway44/margin-memory-bench.git && cd margin-memory-bench
uv sync && uv run pytest        # 431 pass, 52 skipped (they need Margin or the model stack); counts measured 2026-12-20
```

## Repeat the retrieval run

1. Put the LongMemEval files in `~/margin-bench-data/longmemeval/` (or set `MARGIN_BENCH_DATA`) and check their SHA-256 against the results README.
2. Install `llama-server` (llama.cpp build 12774 or later) and the three GGUF models in `~/margin-bench-data/models/`.
3. Point at a Margin clone: `export MARGIN_REPO=<path to margin>`. The FTS5 arms read its `store/src`.
4. Run:
   ```
   uv run python -m margin_bench.retrieval.evaluate --arms r0-user,r2-bge --dump out.jsonl
   uv run python -m margin_bench.retrieval.paired out.jsonl
   ```

The saved `raw/*.scores.jsonl.gz` files rebuild every paired table with no model at all.

## Run the end-to-end adapter

Also set `MARGIN_CLI=<margin>/ui/apps/margin-cli/dist/bin.js` (build it with `npm run build:all` there; Node 24). Then:

```
python -m margin_bench.e2e.run --cli $MARGIN_CLI --work <neutral folder outside git> \
  --questions longmemeval_s_cleaned.json --mode 1 --window 16384 \
  --subset src/margin_bench/e2e/fixtures/subset-36.json
```

followed by `margin_bench.e2e.judge_run` and `margin_bench.e2e.report`. The runner refuses a `--work` folder inside a git checkout or whose path hints at the benchmark (the model reads that path), so use something like `~/w/a`. Plan: [`docs/plans/longmemeval-adapter.md`](docs/plans/longmemeval-adapter.md).

## Other benchmarks on this runner (lanes)

The runner is LongMemEval-only until a package registers a "lane" (`src/margin_bench/e2e/lanes.py`): single-call arms with their prompts, metrics for `python -m margin_bench.e2e.score --metric <name>`, words a work path must not hold, and a dataset label. A package offers its lane through the entry point group `margin_bench.lanes`; installing it is enough. Questions that share one fed history carry the same `feed_id` in the converted file. The long-context benchmarks (Lost in the Middle, RULER, NoLiMa) live in their own repository, margin-longcontext-bench, built on this.

## Layout

| Path | What |
|---|---|
| `src/margin_bench/retrieval/` | loaders, ranking arms, scoring, evaluate / paired commands |
| `src/margin_bench/e2e/` | adapter, judge, analysis, reports |
| `tests/` | offline tests with invented fixtures |
| `docs/plans/` | the pre-registered plans, written before any run |
| `docs/results/` | saved tables, per-question scores, checksums |
| `scripts/` | `check-privacy.sh` and test shortcuts |

Every results file records the Margin commit and CLI version it was run against.

## Licences

Code: MIT. LongMemEval data and scripts: MIT; the official judge prompts are vendored unchanged with a pinned hash, keep their notice if you redistribute them. No LoCoMo data (non-commercial) is used. Models are downloaded separately under their own licences (bge-small MIT; nomic-embed and the rerankers Apache-2.0); check the chat, summary and judge models' licences before redistributing outputs.

Related: [margin-bench-coding-models](https://github.com/botchway44/margin-bench-coding-models), [margin-bench-serving-settings](https://github.com/botchway44/margin-bench-serving-settings).
