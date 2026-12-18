"""The statistics of the pre-registered rule (docs/plans/longmemeval-adapter.md section 6), in plain Python: no library, so every number can be checked by hand.

- `mcnemar_exact`: two-sided exact McNemar test on the discordant pairs (b, c). Under "no difference" each discordant pair is a fair coin, so with n = b + c and
  k = min(b, c) the p-value is min(1, 2 * P(Binomial(n, 1/2) <= k)). Computed with whole numbers (math.comb), as a Fraction first, so nothing is rounded early.
- `holm`: Holm's step-down correction. Sort the p-values ascending; the i-th (from 1) is multiplied by (m - i + 1), capped at 1, and the adjusted values are made
  non-decreasing in that order. A comparison is "significant" when its adjusted p is below 0.05.
- `bootstrap`: the paired percentile bootstrap, the same convention as -m margin_bench.retrieval.paired (10,000 resamples, seed 20261217, the values at
  index int(0.025 * B) and int(0.975 * B) of the sorted resampled statistics).
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import comb

SEED = 20261217
RESAMPLES = 10_000
ALPHA = 0.05


def mcnemar_fraction(b: int, c: int) -> Fraction:
    """The exact two-sided p-value as a fraction. b = pairs only the first arm got right, c = pairs only the second arm got right."""
    if b < 0 or c < 0:
        raise ValueError("discordant counts cannot be negative")
    n = b + c
    if n == 0:
        return Fraction(1)
    tail = sum(comb(n, i) for i in range(min(b, c) + 1))
    return min(Fraction(1), Fraction(2 * tail, 2**n))


def mcnemar_exact(b: int, c: int) -> float:
    return float(mcnemar_fraction(b, c))


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-adjusted p-values, in the order given."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: (p_values[i], i))
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


@dataclass(frozen=True)
class Interval:
    low: float
    high: float
    defined: int  # resamples in which the statistic existed (it can be undefined, e.g. recovery with a zero denominator)
    resamples: int

    @property
    def usable(self) -> bool:
        """A statistic that was undefined in more than 5% of the resamples gets no interval."""
        return self.defined * 20 >= self.resamples * 19


def bootstrap(n: int, statistic: Callable[[list[int]], float | None], seed: int = SEED, resamples: int = RESAMPLES) -> Interval | None:
    """Resample the `n` question positions with replacement `resamples` times and give the 95% percentile interval of `statistic(positions)`; None when n is 0."""
    if n == 0:
        return None
    rng = random.Random(seed)
    values: list[float] = []
    for _ in range(resamples):
        value = statistic([rng.randrange(n) for _ in range(n)])
        if value is not None:
            values.append(value)
    if not values:
        return Interval(float("nan"), float("nan"), 0, resamples)
    values.sort()
    low = values[int(0.025 * len(values))]
    high = values[min(len(values) - 1, int(0.975 * len(values)))]
    return Interval(low, high, len(values), resamples)


def mean_difference(a: Sequence[bool], b: Sequence[bool]) -> Callable[[list[int]], float | None]:
    """Statistic: accuracy of `a` minus accuracy of `b` on the resampled positions."""
    return lambda idx: sum(int(a[i]) - int(b[i]) for i in idx) / len(idx)


def recovery(margin: Sequence[bool], floor: Sequence[bool], oracle: Sequence[bool]) -> Callable[[list[int]], float | None]:
    """Statistic: (margin - floor) / (oracle - floor) on the resampled positions; undefined (None) when oracle does not beat floor there."""
    def stat(idx: list[int]) -> float | None:
        gap = sum(int(oracle[i]) - int(floor[i]) for i in idx)
        if gap <= 0:
            return None
        return sum(int(margin[i]) - int(floor[i]) for i in idx) / gap
    return stat


MIN_GAP = 5  # questions: the owner-suggested smallest oracle - floor gap for which a recovery is worth printing


def recovery_gap(floor: Sequence[bool], oracle: Sequence[bool]) -> int:
    """oracle minus floor, in questions: the denominator of recovery. A recovery over a gap of 1 or 2 questions is noise divided by noise."""
    return sum(int(o) - int(f) for f, o in zip(floor, oracle))


def recovery_point(margin: Sequence[bool], floor: Sequence[bool], oracle: Sequence[bool], min_gap: int = MIN_GAP) -> float | None:
    """The recovery of the whole sample, or None when the gap (oracle - floor) is below `min_gap` questions or not above 0."""
    if recovery_gap(floor, oracle) < max(1, min_gap):
        return None
    return recovery(margin, floor, oracle)(list(range(len(margin))))


def required_net(discordant: int, alpha: Fraction = Fraction(1, 20)) -> int | None:
    """The smallest net count (b - c, with b + c = `discordant`, b the winner) whose exact McNemar p is below `alpha`; None when even all-for-one is not enough."""
    best: int | None = None
    for c in range(discordant // 2 + 1):
        b = discordant - c
        if b > c and mcnemar_fraction(b, c) < alpha:
            best = b - c
        else:
            break
    return best
