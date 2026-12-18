"""Retrieval-only benchmark (docs/plans/memory-search-compare.md, C-434). Measurement code, not part of the product and not run by pytest.

Layout (filled in slice by slice):

    margin_bench/retrieval/            this package: loaders, the ranking arms, scoring, the paired bootstrap
    evaluate.py    (next to memory_eval.py) the command line that runs arms over a set and writes a result table

Public datasets are never in the repo. They live in a folder outside every checkout, found through `data_dir()`.
"""

from __future__ import annotations

import os
from pathlib import Path

DATA_ENV = "MARGIN_BENCH_DATA"  # where the downloaded datasets are (default below); never inside a repo


def data_dir() -> Path:
    """The folder that holds the downloaded datasets (LongMemEval under `longmemeval/`, with its SHA256SUMS)."""
    return Path(os.environ.get(DATA_ENV) or Path.home() / "margin-bench-data").expanduser()
