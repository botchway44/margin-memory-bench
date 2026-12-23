"""Long-context retrieval benchmarks: Lost in the Middle (`litm`) and NoLiMa (`nolima`). Retrieval only, no chat model.

Both reuse the arms of `margin_bench.retrieval`: Margin's FTS5 file index (read from MARGIN_REPO), the bge-small dense arm, and reciprocal rank fusion.
`common` holds what the two share: the rankings, the metrics and the paired cluster bootstrap.
"""
