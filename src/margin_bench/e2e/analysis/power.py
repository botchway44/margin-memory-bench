"""The power statement: how big a net win the exact McNemar test needs before it can say anything."""

from __future__ import annotations

from fractions import Fraction

from .stats import mcnemar_fraction, required_net

DISCORDANT = (6, 10, 15, 20)


def table(n_questions: int = 36, family: int = 5) -> list[tuple[int, str | None, str | None]]:
    """(discordant pairs, split needed uncorrected, split needed at the smallest Holm threshold 0.05 / family)."""
    rows: list[tuple[int, str | None, str | None]] = []
    for d in DISCORDANT:
        cells: list[str | None] = []
        for alpha in (Fraction(1, 20), Fraction(1, 20) / family):
            net = required_net(d, alpha)
            if net is None:
                cells.append(None)
            else:
                b = (d + net) // 2
                cells.append(f"{b}/{d - b}: net {net} = {100 * net / n_questions:.0f} points of {n_questions}")
        rows.append((d, cells[0], cells[1]))
    return rows


def render(n_questions: int = 36, family: int = 5) -> str:
    lines = ["# Power", "",
             (f"With {n_questions} paired questions, the exact McNemar test needs this split of the discordant pairs (winner/loser) to give p below the threshold. "
              "The first column is the plan's uncorrected 0.05; the second is the threshold the smallest p must beat after Holm over the "
              f"{family} primary comparisons (0.05 / {family} = 0.01). The plan's section 6 power numbers are the first column; Holm makes the first-ranked comparison stricter."), "",
             "| discordant pairs | uncorrected, p < 0.05 | Holm, smallest of 5, p < 0.01 |", "|---|---|---|"]
    for d, plain, holmed in table(n_questions, family):
        lines.append(f"| {d} | {plain or 'cannot'} | {holmed or 'cannot'} |")
    lines += ["", f"Example: a 6/0 split gives p = {float(mcnemar_fraction(6, 0)):.5f} (2 / 2^6), a 5/0 split p = {float(mcnemar_fraction(5, 0)):.4f}, an 8/0 split p = {float(mcnemar_fraction(8, 0)):.5f}.", "",
              ("So a small subset can only show a large effect. 'No difference shown' is not 'no difference': the hybrid-vs-FTS5 question, whose retrieval-only gain is small, "
               "will almost certainly read 'no difference shown' on the main subset, and the labelled secondary subset is where to look.")]
    return "\n".join(lines) + "\n"
