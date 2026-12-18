"""The analysis of the LongMemEval end-to-end run (C-434, slice S3): the rule of docs/plans/longmemeval-adapter.md section 6, fixed before any run.

    stats.py        exact McNemar, Holm, the paired bootstrap, recovery, the power table; plain Python, no library
    outcomes.py     reads the result files (S1's schema) and the judge verdicts into per-question correct/incorrect cells, and pairs two cells
    comparisons.py  the pre-registered comparisons P1 to P3 and the labelled secondary one, with Holm over the primary family
    tables.py       T1 accuracy, T2 recovery, T3 per type, T4 live vs folded (markdown)
    tables_cost.py  T5 tool use, T6 cost, T7 judge agreement (markdown)
    power.py        the power statement (markdown)

`python -m margin_bench.e2e.report` ties them together. Nothing here runs a model.
"""
