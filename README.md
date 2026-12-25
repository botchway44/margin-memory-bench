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

## Lost in the Middle on Margin: original variant (the main experiment)

This is the paper's data in its original form: the original questions, ALL accepted answers (the alias list), the original 20 passages in the original order with the gold at the file's position (0, 4, 9, 14 or 19), distractors that contain the answer included (the paper tolerates them). Nothing is replaced, screened or filtered by what the model might know; a question is skipped only when a file has no usable record (counted). Data: the 20-document NaturalQuestions files of [Lost in the Middle](https://github.com/nelson-liu/lost-in-the-middle) (Liu et al. 2023, code MIT, data CC BY-SA 4.0 derived from NaturalQuestions, Kwiatkowski et al. 2019, CC BY-SA 3.0); it stays OUTSIDE git, and so do the converted files.

```
python -m margin_bench.longctx.convert_litm --data <lost-in-the-middle folder> --out <folder outside git> --sample 300 --seed 7          # form single (default)
python -m margin_bench.longctx.convert_litm --data <...> --out <another folder outside git> --form bundle --bundles 4                      # form bundle (optional)
python -m margin_bench.e2e.run --cli $MARGIN_CLI --work <neutral folder> --questions <out>/questions.json --mode 1 --window 16384 \
  --arm margin --arm paper-closedbook --arm paper-oracle --arm paper-full --paper-max-tokens 4096 --expect-max-turns 200
python -m margin_bench.e2e.run ... --arm paper-full-suffix --arm paper-closedbook-suffix --control-sample 50 --paper-max-tokens 4096 --expect-max-turns 200     # the suffix control, see below
python -m margin_bench.e2e.score --work <neutral folder> --questions <out>/questions.json
python -m margin_bench.e2e.litm_report --work <neutral folder> --questions <out>/questions.json
```

What is original and what Margin changes. The three paper-style arms (`paper-closedbook`, `paper-oracle`, `paper-full`) are the original single-prompt form: one llama-server call each, the paper's two QA templates (closed book; multi-document QA with `Document [k](Title: t) text` lines in the file's order), the bare NQ question and temperature 0. Answer limit: the paper limits generation to 100 new tokens for non-reasoning models. Our reader thinks before answering, so the limit covers thinking plus answer (4096, the default of these arms for this variant and the same as the LongMemEval paper arm; `--paper-max-tokens 100` is the paper's own number and truncates a thinking model inside its thinking). Only the final answer is scored, on its first line, as the paper does. Each result records `finish_reason` and the thinking tokens; a result that stopped on `length` is flagged. An optional control (documented, not run): a no-thinking 100-token run, labelled as a different reader mode. Margin's form A changes only the DELIVERY: the same 20 documents (the same `Document [k](Title: t) text` strings) are fed as 20 user turns of a chat history, each answered `Noted.`, then the question is asked through margin-cli with its tools. Every Margin arm is asked `<NQ question>? Answer in a few words.` so a chat model answers short; the paper arms ask the bare question. The feed carries no id, flag or position (`has_answer` marks the gold turn for the evidence analysis only and is never fed).

Forms. `single` (A, the main form, closest to the original): each (question, position) is its own feed with its own `feed_id`, nothing is shared between questions; a sample of N questions (default 300, seeded, from the 2,655) is used at all five positions so the position curve can be drawn (N x 5 feeds). The feed is about 3.7K estimated tokens (max 4.1K) at every position, so it fits any window; the converter does not depend on the window. `bundle` (B, optional): 10 questions share one feed of about 200 passages (their gold passages at Latin-square depths plus every question's 19 distractors, about 36K estimated tokens), with the original answers and no replacement, so that memory and compaction matter.

Scoring is the paper's `best_subspan_em` over all accepted answers, applied as the paper's `evaluate_qa_responses.py` applies it: to the FIRST LINE of the response only (so a model cannot pass by copying the context), after the `<think>` blocks are cut; `any_line` records the whole-response result as a diagnostic; `strict` is a whole-word variant next to it; long answers and refusals are flagged for a hand check (`said_original` belongs to the counterfactual variant only).

Source pin. The templates, the metric and the generation defaults were read (not run) from the paper's repository at commit `29b8a6d042ce29abccee3db1a73171a107d7e6af`; the sha256 of every file read is in `margin_bench.longctx.litm_original.PAPER_FILES` and in every `side.json`. A test checks that the two templates in the code are those files byte for byte, and the scorer's cases were produced by running the paper's own metric.

Comparing with the paper. Numbers are comparable with the paper's only for the same reader model; ours is a local quantised model, and the paper's absolute accuracies were for other models. What is comparable is the SHAPE: the accuracy-by-position curve of the paper arms, and Margin's arms against them on identical documents. The answer limit is part of the run configuration: a resume under another one is refused, and an explicit `--paper-max-tokens 4096` hashes differently from leaving it unset (the same number, but written down), so pass it the same way every time.

Cost. Prefill is about 940 tokens/s here, so a 20-document prompt of 4-5K tokens takes about 5 s: `paper-full` costs about N x 5 x 5 s (300 questions: 2 h 05 min). `paper-closedbook` and `paper-oracle` are the same prompt at all five positions, so they run once per question (for the position-0 id; the runner reports how many calls it left out). Margin arms add the feed (20 turns) and the tool loop per feed. The paper arms are keyed by window and do not depend on it: run them in ONE invocation at one window (the runner refuses several), and it refuses a run whose prompts plus the answer limit do not fit the window (`paper-full` on the bundle form at 16K, or form A below about 5K with a 4096 limit).

What form A can and cannot show. Each feed is about 3.7K tokens (max 4.1K), so at 16K nothing compacts and nothing needs retrieving: Margin's form A there measures whether Margin's request shape and tools change the position curve compared with `paper-full`; it says nothing about memory. `floor` is the same feed as `margin` there, so skip it in form A (the runner notes it). To exercise memory with the original 20-document items, run Margin at a small window where the fold triggers (W=6144 always folds, 8192 sometimes), or use the bundle form; both are Margin's form, not the paper's setting.

The Margin `oracle` arm is not the paper's oracle here: its sessions hold ten documents (`SESSION_TURNS`), so the gold passage arrives with nine others. The runner refuses it for this dataset; `paper-oracle` is the oracle.

Confound, kept on purpose and documented: Margin arms are asked `<q>? Answer in a few words.` and the paper arms the bare question. Optional control for the run plan: `paper-full` with the suffix on about 50 questions x 5 positions.

Suffix control and the summary. Margin's arms are asked `<q>? Answer in a few words.` and the paper arms the bare question, which matters: our reader writes a line such as `**Short answer:**` before the answer, so the paper's first-line rule scores the reply's layout as much as the answer (in the pilot the same `paper-full` replies scored 61/100 by the first line and 95/100 over the whole reply, while Margin, asked with the suffix, scored 90/100 both ways). `paper-full-suffix` is the paper's full prompt with the question replaced by exactly what Margin's arms ask, with the same limit, scoring and resume (`paper-closedbook-suffix` likewise, position 0 only); `--control-sample K` runs the two for K questions (all five positions of each) chosen by a fixed seed from the questions given, so 50 are selected the same way every time. `python -m margin_bench.e2e.litm_report` prints, per arm and per gold position, the paper-rule score and the whole-reply score side by side, with n, empty replies, `finish_reason` length, ended-early runs, and Margin's tool calls and compactions, then the paired comparison of each Margin cell with `paper-full-suffix` BY QUESTION (the five positions of a question are averaged first, they are not independent; exact two-sided sign test on the questions that are not tied). Run `score` first. Real runs pass `--expect-max-turns 200` (the CLI's turn limit is part of the run configuration).

Measured pilot cost (N=20 x 5 positions, 240 runs, 0 failures, 58.5 minutes): about 20 s per Margin run including feed and snapshot, 14.7 s per `paper-full` call, 13 s per closed-book call, 4.8 s per oracle call. N=300 x 5 positions x the four arms (Margin, `paper-full`, closed book and oracle) is therefore about 15 hours.

Run order: the paper arms and Margin at window 16384 with `--paper-max-tokens 4096 --expect-max-turns 200` (one invocation for the paper arms); then the suffix control (`--control-sample 50`); then a Margin-only memory run at W=6144.

Suggested first run. (1) Pilot: N=20 x 5 positions at window 16384 with `--paper-max-tokens 4096`: `paper-full` and `margin` on all 100 feeds, `paper-closedbook` and `paper-oracle` on the position-0 ids; check empty answers, `finish_reason` length, tool use, 0 compactions and the first-line scorer. (2) Then N=300. (3) Then a Margin-only memory run at W=6144. (4) Then the bundle form.

Data quirk. NQ line 1451 has an alias `*` that normalises to nothing and so counts as correct for any response, in the paper too; such questions are counted in `side.json` (`questions_with_an_alias_that_normalises_to_nothing`), never dropped.

## Lost in the Middle on Margin: counterfactual variant (optional extra)

What it measures: whether Margin's memory (summaries, notebook, search) lets the model find ONE passage among about 200 (26-35K tokens of passages fed as a chat history), compared with the floor (what fits in the window) and the oracle. It is end to end: the same runner, the same feed, the same ask as the LongMemEval path, but scored without a judge.

Data: the 20-document NaturalQuestions files of [Lost in the Middle](https://github.com/nelson-liu/lost-in-the-middle) (Liu et al. 2023, code MIT, data CC BY-SA 4.0 derived from NaturalQuestions, Kwiatkowski et al. 2019, CC BY-SA 3.0). Keep the data OUTSIDE git. This repo holds the converter and the scorer only; the converted passages are a derivative under the same CC BY-SA licence and are not committed.

Counterfactual: in each question's gold passage the gold answer is replaced, everywhere it occurs, by a different value of the same type and size taken from other questions' gold answers (seeded). The variant covers who / when (what year) / where / how-many questions only: a year replaces a year, digits replace digits, 2-3 capitalised alphabetic words replace a who answer, 1-2 such words a where answer; every other question type is skipped, as is any question where part of the original (another accepted answer, a word of it, a substring such as "1990s") would survive in the passage. The right answer is what the passage now says, so the model cannot know it from training, and no screening of known questions is needed. Questions whose answer is not verbatim in the gold passage are skipped and counted. A bundle is the gold passages of 10 questions at 10 different depths plus their 19 hard negatives each, one passage per user turn; the 10 questions share one fed history and each is asked on its own copy.

```
python -m margin_bench.longctx.convert_litm --variant counterfactual --data <lost-in-the-middle folder> --out <folder outside git> --bundles 4 --seed 7
python -m margin_bench.e2e.run --cli $MARGIN_CLI --work <neutral folder> --questions <out>/questions.json --mode 1 --window 16384 --arm margin --arm floor
python -m margin_bench.e2e.score --work <neutral folder> --questions <out>/questions.json
```

A bundle is about 30-35K estimated tokens, so 16K is the main margin-vs-floor cell (the floor sees about half of it and the memory has to compact), 32K is a mild-compaction cell, and 64K is only an everything-fits ceiling (floor holds the whole bundle there). Mode 2 (one chat per session) does not compact and tests search only.

`score` is the paper's `best_subspan_em` (the normalised right answer occurs in the normalised response, `<think>` blocks cut out first); a stricter whole-word variant is written next to it (`strict`). Answers over 40 words, refusals, and answers that contain the ORIGINAL answer (`said_original`, from `side.json`) are flagged for a hand check. `--questions` is required and must be outside the work folder. `side.json` (original answer, replacement, depth of every question) stays with the converted data and is never shown to the model.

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
