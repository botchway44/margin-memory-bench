"""LongMemEval end to end through margin-cli (docs/plans/longmemeval-adapter.md, C-434). Measurement code, not part of the product.

Layout (slice S1, the skeleton):

    feed.py        a LongMemEval question -> the files `margin-cli seed` / `ingest` read (Mode 1: one chat; Mode 2: one chat per session)
    procs.py       free ports, the live-port refusal, child processes started and stopped by PID
    servers.py     the model servers: the scripted fake (tests) or the real llama-servers (later runs), as command lines
    fake_llama.py  the scripted llama-server, run as its own process (`python -m margin_bench.e2e.fake_llama`)
    cli.py         runs `margin-cli` as a subprocess and reads its JSON-line events
    results.py     one result file per question and arm, written atomically; resume skips finished ones
    runner.py      one question, one mode, one window, one arm: stack, feed, ask, result
    run.py         the command line: `python -m margin_bench.e2e.run`
    judge/         the judge (slice S2): official prompts, pre-check, labels, hand-label export and agreement; see judge/__init__.py
    judge_fake.py  a scripted judge server for the offline tests

Slice S3 (floor, oracle, subsets, analysis):

    arms.py        the arms and what each feeds: margin, floor (newest turns that fit), oracle (evidence sessions only), paper-oracle
    paper.py       the paper-oracle arm: the LongMemEval reader prompt, one chat call to the answering server
    subset.py      the seeded 36-question draw and the hybrid/FTS5 disagreement list (`python -m margin_bench.e2e.subset`); ids in fixtures/subset-*.json
    analysis/      exact McNemar, Holm, bootstrap, recovery, the pre-registered comparisons, tables T1 to T7, the power statement
    report.py      `python -m margin_bench.e2e.report --work <folder> --out <folder>`: result files + judge verdicts -> markdown tables
    fakeset.py     the fixed fake result set the analysis tests use

Slice S3b (glue between the answers and the judge):

    judge_run.py   `python -m margin_bench.e2e.judge_run --work <folder> --judge-url <URL>`: judge every result without a verdict, resumable, live ports refused
    evidence.py    `evidence_live_at_question` and `evidence_tool`, measured from the request dumps at run time; the exact definitions are in its docstring

The package is not run by pytest as a whole; its offline tests are in `tests/e2e/` (pytest collects them from there).
"""
