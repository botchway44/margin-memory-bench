"""The judge of the LongMemEval end-to-end run (C-434, slice S2). Measurement code, not part of the product.

    official_evaluate_qa.py.txt  the official LongMemEval script, byte for byte (a .txt so nothing imports or lints it)
    prompts.py       the five official prompt templates, read out of that file; the pinned sha256
    client.py        sends one prompt to an OpenAI-style chat server and returns the raw reply; the official and the strict yes/no
    normalise.py     text to comparable tokens: case, punctuation, number words, date forms
    precheck.py      the deterministic check for short gold answers and abstention: yes, no or undecided
    judge.py         pre-check first, the model when undecided; one Verdict per answer that records the path that decided
    report.py        counts per path and per type, official and strict accuracy
    handlabel.py     the blind stratified sample for the owner: JSONL, a readable sheet, a label template, and reading the labels back
    agreement.py     agreement, Cohen's kappa, the confusion table per type, and the 'judge trusted' verdict (>= 0.90)
"""
