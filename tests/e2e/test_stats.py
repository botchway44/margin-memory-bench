"""The statistics, against values worked out by hand (C-434, slice S3). Every expected number has its arithmetic next to it."""

from __future__ import annotations

import random
from fractions import Fraction

import pytest

from margin_bench.e2e.analysis.stats import (
    RESAMPLES,
    SEED,
    bootstrap,
    holm,
    mcnemar_exact,
    mcnemar_fraction,
    mean_difference,
    recovery,
    recovery_gap,
    recovery_point,
    required_net,
)

# p = min(1, 2 * P(X <= min(b, c))), X ~ Binomial(b + c, 1/2); the tail is sum of C(n, i) for i <= k, over 2^n.
MCNEMAR = [
    # (b, c, p as a fraction, the arithmetic)
    (6, 0, Fraction(1, 32), "n=6, k=0: C(6,0)=1 -> 2*1/64"),
    (5, 0, Fraction(1, 16), "n=5, k=0: 2*1/32"),
    (9, 1, Fraction(22, 1024), "n=10, k=1: (1+10)=11 -> 2*11/1024"),
    (8, 2, Fraction(112, 1024), "n=10, k=2: 1+10+45=56 -> 2*56/1024"),
    (12, 3, Fraction(1152, 32768), "n=15, k=3: 1+15+105+455=576 -> 2*576/32768"),
    (11, 4, Fraction(3882, 32768), "n=15, k=4: 576+1365=1941 -> 2*1941/32768"),
    (15, 5, Fraction(43400, 1048576), "n=20, k=5: 1+20+190+1140+4845+15504=21700 -> 2*21700/2^20"),
    (14, 6, Fraction(120920, 1048576), "n=20, k=6: 21700+38760=60460 -> 2*60460/2^20"),
    (3, 3, Fraction(1), "n=6, k=3: 1+6+15+20=42 -> 2*42/64 = 1.3125, capped at 1"),
    (0, 0, Fraction(1), "no discordant pairs: nothing to test, p = 1"),
    (1, 0, Fraction(1), "n=1, k=0: 2*1/2 = 1"),
    (12, 0, Fraction(1, 2048), "n=12, k=0: 2*1/4096"),
]


@pytest.mark.parametrize("b,c,expected,arithmetic", MCNEMAR, ids=[m[3] for m in MCNEMAR])
def test_exact_mcnemar_equals_the_hand_worked_p_value(b: int, c: int, expected: Fraction, arithmetic: str) -> None:
    assert mcnemar_fraction(b, c) == expected, arithmetic
    assert mcnemar_fraction(c, b) == expected  # two-sided: the order of the arms does not matter
    assert mcnemar_exact(b, c) == float(expected)


def test_mcnemar_rejects_negative_counts() -> None:
    with pytest.raises(ValueError):
        mcnemar_fraction(-1, 3)


def test_the_plans_power_table_is_reproduced() -> None:
    """Plan section 6: exact McNemar needs 6/0 with 6 discordant pairs, 9/1 with 10, 12/3 with 15 and 15/5 with 20 (net 6, 8, 9, 10)."""
    assert [required_net(d) for d in (6, 10, 15, 20)] == [6, 8, 9, 10]
    assert required_net(5) is None  # 5/0 gives 1/16 = 0.0625, not enough
    # With Holm over 5 the smallest p must beat 0.01 (not what the plan's table says):
    # d=6: 6/0 = 0.03125 no -> None.  d=10: 10/0 = 2/1024 = 0.00195 yes, 9/1 = 0.0215 no -> net 10.
    # d=15: 13/2 = 2*(1+15+105)/32768 = 0.00739 yes, 12/3 = 0.0352 no -> net 11.  d=20: 17/3 = 2*1351/2^20 = 0.00258 yes, 16/4 = 2*6196/2^20 = 0.0118 no -> net 14.
    one_in_a_hundred = Fraction(1, 100)
    assert [required_net(d, one_in_a_hundred) for d in (6, 10, 15, 20)] == [None, 10, 11, 14]


def test_holm_steps_down_by_hand() -> None:
    # m = 5, sorted: 0.001 (x5 = 0.005), 0.02 (x4 = 0.08), 0.03 (x3 = 0.09), 0.04 (x2 = 0.08 -> raised to 0.09 to stay non-decreasing), 0.9 (x1 = 0.9)
    given = [0.03, 0.9, 0.001, 0.04, 0.02]
    got = holm(given)
    assert got == pytest.approx([0.09, 0.9, 0.005, 0.09, 0.08])
    # an unadjusted 0.03 and 0.04 and 0.02 would all pass 0.05; after Holm only the 0.001 does
    assert [p < 0.05 for p in got] == [False, False, True, False, False]


def test_holm_caps_at_one_and_keeps_ties_in_order() -> None:
    assert holm([0.5, 0.5, 0.6]) == [1.0, 1.0, 1.0]  # 0.5*3 = 1.5 -> 1, 0.5*2 = 1, 0.6*1 -> max(1, 0.6) = 1
    assert holm([0.01]) == [0.01]
    assert holm([]) == []


def test_bootstrap_of_a_constant_difference_has_a_zero_width_interval() -> None:
    a, b = [True] * 8, [False] * 8
    interval = bootstrap(8, mean_difference(a, b))
    assert interval is not None and (interval.low, interval.high) == (1.0, 1.0) and interval.usable


def test_bootstrap_is_reproducible_and_seeded() -> None:
    a = [True, True, False, True, False, True, True, False, True, True]
    b = [True, False, False, False, False, True, False, False, True, False]
    first, again = bootstrap(10, mean_difference(a, b)), bootstrap(10, mean_difference(a, b))
    assert first == again and first is not None
    drawn: dict[int, list[int]] = {}
    for seed in (SEED, SEED + 1):
        def record(idx: list[int], seed: int = seed) -> float:
            drawn[seed] = idx
            return 0.0
        bootstrap(10, record, seed=seed, resamples=1)
    assert drawn[SEED] != drawn[SEED + 1]  # another seed resamples other questions (the 95% bounds of such a small sample can still coincide)
    # the point difference is 7/10 - 3/10 = 0.4 and the interval brackets it
    assert first.low <= 0.4 <= first.high and first.resamples == RESAMPLES == 10_000
    # the same convention as paired.py: sorted resampled means at index int(0.025 B) and int(0.975 B), index draws with randrange
    rng = random.Random(SEED)
    means = sorted(sum((a[i] - b[i]) for i in (rng.randrange(10) for _ in range(10))) / 10 for _ in range(RESAMPLES))
    assert (first.low, first.high) == (means[250], means[9750])


def test_bootstrap_of_nothing_is_none() -> None:
    assert bootstrap(0, mean_difference([], [])) is None


def test_recovery_by_hand() -> None:
    # 6 questions. floor right on q0 q1; margin right on q0 q1 q2 q3; oracle right on q0 q1 q2 q3 q4 q5.
    floor = [True, True, False, False, False, False]
    margin = [True, True, True, True, False, False]
    oracle = [True] * 6
    # (4 - 2) / (6 - 2) = 0.5
    assert recovery_point(margin, floor, oracle, min_gap=1) == pytest.approx(0.5)
    # the oracle does not beat the floor: undefined, not infinity
    assert recovery_point(margin, oracle, floor, min_gap=1) is None
    assert recovery_point(margin, floor, floor, min_gap=1) is None
    # resampling only q2 q2 q2 q4 q4 q4: floor 0, margin 3, oracle 6 -> (3-0)/(6-0) = 0.5 ; resampling q0 q0 only: oracle - floor = 0 -> undefined
    stat = recovery(margin, floor, oracle)
    assert stat([2, 2, 2, 4, 4, 4]) == pytest.approx(0.5)
    assert stat([0, 0]) is None


def test_recovery_interval_counts_the_resamples_where_it_exists() -> None:
    floor = [True] + [False] * 5
    margin = [True, True, False, False, False, False]
    oracle = [True, True, True, True, False, False]
    interval = bootstrap(6, recovery(margin, floor, oracle))
    assert interval is not None and 0 < interval.defined <= interval.resamples


def test_a_recovery_over_a_tiny_gap_is_not_a_number() -> None:
    """oracle - floor = 1 question: (4 - 0) / 1 = 4.0 is arithmetic, not a measurement. Below the minimum gap (default 5 questions) there is no point estimate."""
    margin, floor, oracle = [True] * 4, [False] * 4, [True, False, False, False]
    assert recovery_point(margin, floor, oracle, min_gap=1) == 4.0
    assert recovery_point(margin, floor, oracle) is None
    assert recovery_point([True] * 5 + [False], [False] * 6, [True] * 5 + [False]) == pytest.approx(1.0)  # a gap of exactly 5 is enough
    assert recovery_gap(floor, oracle) == 1
