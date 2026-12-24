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

## Lost in the Middle on Margin: counterfactual variant

What it measures: whether Margin's memory (summaries, notebook, search) lets the model find ONE passage among about 200 (26-35K tokens of passages fed as a chat history), compared with the floor (what fits in the window) and the oracle. It is end to end: the same runner, the same feed, the same ask as the LongMemEval path, but scored without a judge.

Data: the 20-document NaturalQuestions files of [Lost in the Middle](https://github.com/nelson-liu/lost-in-the-middle) (Liu et al. 2023, code MIT, data CC BY-SA 4.0 derived from NaturalQuestions, Kwiatkowski et al. 2019, CC BY-SA 3.0). Keep the data OUTSIDE git. This repo holds the converter and the scorer only; the converted passages are a derivative under the same CC BY-SA licence and are not committed.

Counterfactual: in each question's gold passage the gold answer is replaced, everywhere it occurs, by a different value of the same type and size taken from other questions' gold answers (seeded). The variant covers who / when (what year) / where / how-many questions only: a year replaces a year, digits replace digits, 2-3 capitalised alphabetic words replace a who answer, 1-2 such words a where answer; every other question type is skipped, as is any question where part of the original (another accepted answer, a word of it, a substring such as "1990s") would survive in the passage. The right answer is what the passage now says, so the model cannot know it from training, and no screening of known questions is needed. Questions whose answer is not verbatim in the gold passage are skipped and counted. A bundle is the gold passages of 10 questions at 10 different depths plus their 19 hard negatives each, one passage per user turn; the 10 questions share one fed history and each is asked on its own copy.

```
python -m margin_bench.longctx.convert_litm --data <lost-in-the-middle folder> --out <folder outside git> --bundles 4 --seed 7
python -m margin_bench.e2e.run --cli $MARGIN_CLI --work <neutral folder> --questions <out>/questions.json --mode 1 --window 16384 --arm margin --arm floor
python -m margin_bench.e2e.score --work <neutral folder> --questions <out>/questions.json
```

A bundle is about 30-35K estimated tokens, so 16K is the main margin-vs-floor cell (the floor sees about half of it and the memory has to compact), 32K is a mild-compaction cell, and 64K is only an everything-fits ceiling (floor holds the whole bundle there). Mode 2 (one chat per session) does not compact and tests search only.

`score` is the paper's `best_subspan_em` (the normalised right answer occurs in the normalised response, `<think>` blocks cut out first); a stricter whole-word variant is written next to it (`strict`). Answers over 40 words, refusals, and answers that contain the ORIGINAL answer (`said_original`, from `side.json`) are flagged for a hand check. `--questions` is required and must be outside the work folder. `side.json` (original answer, replacement, depth of every question) stays with the converted data and is never shown to the model.

## RULER (qa_2 and vt) on Margin

What it measures: the same question as the Lost in the Middle variant for two tasks of RULER (Hsieh et al. 2024, NVIDIA, code Apache-2.0): can Margin's memory (summaries, notebook, search) find the evidence in a chat history that does not fit the window? `qa_2` is multi-hop question answering over HotpotQA paragraphs (CC BY-SA 4.0; two gold paragraphs among distractors); `vt` is variable tracking, fully synthetic and seeded (a value, then `VAR B = VAR A` hops, hidden among filler sentences; the answer is every variable holding the value). The needle-in-a-haystack tasks are not used (they need the Paul Graham essays, which are copyrighted and are not fetched).

Data: `hotpotqa.json` (the HotpotQA dev distractor file) stays OUTSIDE git; `vt` needs no data. The converter writes `questions.json` (LongMemEval-shaped, the 10 questions of a bundle share one fed history, the `answer` field is empty) and `side.json` (the accepted answers, the metric, depth slot and positions, the settings and the RULER source pin) outside git.

```
python -m margin_bench.longctx.convert_ruler --data <folder with hotpotqa.json> --out <folder outside git> --qa-bundles 4 --vt-bundles 4 --tokens 14000 --seed 7
python -m margin_bench.e2e.run --cli $MARGIN_CLI --work <neutral folder> --questions <out>/questions.json --mode 1 --window 16384 --arm margin --arm floor
python -m margin_bench.e2e.score --work <neutral folder> --questions <out>/questions.json
```

Bundle: 10 questions at 10 gold depths (a Latin square over the depth slots; for qa_2 the first supporting paragraph sits at the slot and the second at a random other place; for vt the chain's first line sits at the slot and its hops follow it, in order), fed one unit per user turn (a paragraph, or ten filler lines), the assistant says `Noted.`. `--tokens` is the target feed size in estimated tokens (characters / 3.5): about 14K, so a 16K window compacts a little. A qa_2 bundle is the 10 questions' paragraphs, thinned at random when over the target and padded with paragraphs of other questions when under it. Questions with a yes/no or very short answer, an answer outside both gold paragraphs, or a gold paragraph another question of the bundle also uses are skipped and counted.

Scoring is RULER's own, ported from `scripts/eval/synthetic/constants.py`: `string_match_part` for qa_2 (an accepted answer occurs in the response, lower-cased substring, no normalisation) and `string_match_all` for vt (the fraction of the variable names that occur); `<think>` blocks are cut out first. `official` in a verdict is a full score; `score` is the value RULER reports (vt: the fraction); `strict` wants whole words. The right answers are read from `side.json` only.

Source pin: the task templates and metrics were read from [NVIDIA/RULER](https://github.com/NVIDIA/RULER) at commit `db43f92ff634bbce1c33d1fb15858aec4bba509a`; the sha256 of each file read is in `margin_bench.longctx.ruler_common.RULER_FILES` and in every `side.json`. Wording changes, all because the text is read from a chat history rather than sitting in the prompt: "given documents" becomes "the documents you were given earlier"; the `Answer:` prefix and the "{num_v} variables are assigned" prefix are not given (the latter would reveal the chain length); the vt question asks for variable names separated by commas; documents are not numbered. RULER's tokenizer-based length search is replaced by the character estimate above.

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
