"""The pre-registered comparisons (docs/plans/longmemeval-adapter.md section 6). The list and the rule are fixed here, before any run.

Primary family (Holm over exactly these 5; one that was not run counts as p = 1, so the family size never shrinks):
    P1  Margin-FTS5 vs floor, Mode 1, at 16K, 32K and 64K         (arm `margin`)
    P2  Mode 2 vs Mode 1, Margin-FTS5, at 32K
    P3  Margin-hybrid vs Margin-FTS5, Mode 1, at 64K              (arm `hybrid`, slice S4)
Secondary, reported apart and labelled "selected, not representative" (no correction, its own family of 1):
    S1  Margin-hybrid vs Margin-FTS5, Mode 1, at 64K, on the questions where hybrid and FTS5 disagreed on retrieval alone
Everything else (the other arms, windows, per-type, folded vs live) is descriptive: no test.

"X beats Y" needs the exact two-sided McNemar p, Holm-adjusted, below 0.05; the point is then reported with its net count and a 95% paired-bootstrap interval of the
accuracy difference. Otherwise: "no difference shown". A significant result in the other direction reads "Y beats X".
"""

from __future__ import annotations

from dataclasses import dataclass

from .outcomes import Cell, Outcomes, cell, pair
from .stats import ALPHA, Interval, bootstrap, holm, mcnemar_exact, mean_difference

W16, W32, W64 = 16_384, 32_768, 65_536


@dataclass(frozen=True)
class Spec:
    name: str
    family: str  # "primary" | "secondary"
    a_label: str
    b_label: str
    a: Cell
    b: Cell
    subset: str | None = None  # a named subset of question ids (the secondary list)


def specs() -> list[Spec]:
    primary = [Spec(f"P1 {w // 1024}K", "primary", "Margin-FTS5", "floor", cell("margin", 1, w), cell("floor", 1, w)) for w in (W16, W32, W64)]
    primary.append(Spec("P2 32K", "primary", "Mode 2", "Mode 1", cell("margin", 2, W32), cell("margin", 1, W32)))
    primary.append(Spec("P3 64K", "primary", "Margin-hybrid", "Margin-FTS5", cell("hybrid", 1, W64), cell("margin", 1, W64)))
    secondary = [Spec("S1 64K", "secondary", "Margin-hybrid", "Margin-FTS5", cell("hybrid", 1, W64), cell("margin", 1, W64), subset="hybrid-disagree")]
    return primary + secondary


@dataclass(frozen=True)
class Result:
    spec: Spec
    n: int
    acc_a: float | None
    acc_b: float | None
    only_a: int
    only_b: int
    p: float | None
    p_holm: float | None
    interval: Interval | None

    @property
    def net(self) -> int:
        return self.only_a - self.only_b

    @property
    def verdict(self) -> str:
        if self.n == 0 or self.p is None:
            return "not run"
        decided = self.p_holm if self.p_holm is not None else self.p
        if decided < ALPHA:
            return f"{self.spec.a_label} beats {self.spec.b_label}" if self.net > 0 else f"{self.spec.b_label} beats {self.spec.a_label}"
        return "no difference shown"


def evaluate(outcomes: Outcomes, subsets: dict[str, frozenset[str]] | None = None) -> list[Result]:
    """Every registered comparison against the outcomes; the primary p-values are Holm-adjusted together (m = 5 whatever was run)."""
    subsets = subsets or {}
    raw: list[Result] = []
    for spec in specs():
        only = subsets.get(spec.subset) if spec.subset else None
        paired = pair(outcomes.get(spec.a), outcomes.get(spec.b), only)
        if paired.n == 0:
            raw.append(Result(spec, 0, None, None, 0, 0, None, None, None))
            continue
        interval = bootstrap(paired.n, mean_difference(paired.a, paired.b))
        raw.append(Result(spec, paired.n, sum(paired.a) / paired.n, sum(paired.b) / paired.n, paired.only_a, paired.only_b,
                          mcnemar_exact(paired.only_a, paired.only_b), None, interval))
    primary = [r for r in raw if r.spec.family == "primary"]
    adjusted = iter(holm([r.p if r.p is not None else 1.0 for r in primary]))
    out: list[Result] = []
    for r in raw:
        if r.spec.family == "primary":
            value = next(adjusted)
            out.append(Result(r.spec, r.n, r.acc_a, r.acc_b, r.only_a, r.only_b, r.p, value if r.p is not None else None, r.interval))
        else:
            out.append(r)
    return out


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def render(results: list[Result]) -> str:
    lines = ["# Pre-registered comparisons", "",
             ("Exact two-sided McNemar on the discordant pairs; Holm over the 5 primary comparisons (P1 x3, P2, P3); 95% paired-bootstrap interval of the accuracy difference "
              "(10,000 resamples, seed 20261217). A comparison that was not run counts as p = 1 in the Holm family."), "",
             "| comparison | A | B | n | A acc | B acc | A only | B only | net | p | p (Holm) | 95% interval (A - B, points) | verdict |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for family, title in (("primary", ""), ("secondary", " (secondary: selected, not representative; no correction)")):
        for r in (x for x in results if x.spec.family == family):
            iv = r.interval
            span = f"[{100 * iv.low:+.1f}, {100 * iv.high:+.1f}]" if iv and iv.usable else "-"
            p = "-" if r.p is None else f"{r.p:.4f}"
            ph = "-" if r.p_holm is None else f"{r.p_holm:.4f}"
            label = r.spec.name + title if family == "secondary" else r.spec.name
            lines.append(f"| {label} | {r.spec.a_label} | {r.spec.b_label} | {r.n} | {_pct(r.acc_a)} | {_pct(r.acc_b)} | {r.only_a} | {r.only_b} | {r.net:+d} | {p} | {ph} | {span} | {r.verdict} |")
    return "\n".join(lines) + "\n"
