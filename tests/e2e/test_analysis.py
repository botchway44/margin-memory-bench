"""The comparisons and tables over a fixed fake result set, against p-values and recoveries worked out by hand (C-434, slice S3). See margin_bench/e2e/fakeset.py for the cells."""

from __future__ import annotations

from pathlib import Path

import pytest

from margin_bench.e2e import fakeset
from margin_bench.e2e.analysis import comparisons, outcomes, power, tables, tables_cost
from margin_bench.e2e.analysis.stats import mcnemar_exact

pytestmark = pytest.mark.filterwarnings("error")


@pytest.fixture(scope="module")
def found(tmp_path_factory: pytest.TempPathFactory) -> outcomes.Outcomes:
    work = tmp_path_factory.mktemp("fake-work")
    fakeset.build(work)
    return outcomes.load(work)


def by_name(results: list[comparisons.Result]) -> dict[str, comparisons.Result]:
    return {r.spec.name: r for r in results}


def test_loader_reads_every_cell_and_the_labels(found: outcomes.Outcomes) -> None:
    assert len(found.get(outcomes.cell("margin", 1, fakeset.W16))) == 36 and found.unjudged == {}
    assert sum(o.correct for o in found.get(outcomes.cell("oracle", 2, fakeset.W64)).values()) == 24  # a reference arm is looked up as Mode 1 whatever Mode is asked
    assert sorted(found.arms()) == ["floor", "hybrid", "margin", "oracle", "paper-oracle"]


def test_results_without_a_verdict_are_left_out_not_counted_wrong(tmp_path: Path) -> None:
    fakeset.write(tmp_path, "floor", 1, fakeset.W16, [7], judged=False)
    got = outcomes.load(tmp_path)
    assert got.cells == {} and len(got.unjudged[("floor", 1, fakeset.W16)]) == 36


def test_strict_label_is_read_when_asked(tmp_path: Path) -> None:
    fakeset.write(tmp_path, "floor", 1, fakeset.W16, [7])
    verdict = tmp_path / "judged" / "bg-off" / "mode1" / str(fakeset.W16) / "floor" / "q07.r1.json"
    verdict.write_text(verdict.read_text(encoding="utf-8").replace('"strict": true', '"strict": false'), encoding="utf-8")
    assert outcomes.load(tmp_path, "official").get(("floor", 1, fakeset.W16))["q07"].correct is True
    assert outcomes.load(tmp_path, "strict").get(("floor", 1, fakeset.W16))["q07"].correct is False


# Discordant pairs (A only / B only) and the exact p, by hand:
#   P1 16K  Margin q01-q12 vs floor q07-q12 : only Margin q01-q06 = 6, only floor 0    -> 2 * 1/2^6 = 1/32 = 0.03125
#   P1 32K  only Margin q13-q18, q20-q25 = 12, only floor 0                             -> 2 * 1/2^12 = 1/2048 = 0.00048828125
#   P1 64K  only Margin q13-q17 = 5, only floor 0                                        -> 2 * 1/2^5 = 1/16 = 0.0625
#   P2 32K  Mode 2 only q26-q28 = 3, Mode 1 only q13-q15 = 3                              -> n=6, k=3: 2 * 42/64 > 1 -> 1
#   P3 64K  hybrid only q01-q06 = 6, FTS5 only 0                                          -> 1/32 = 0.03125
#   S1      the same 6 inside the 10 secondary questions q01-q10                          -> 0.03125, no correction
# Holm over the 5 primary p: sorted 0.00048828125 (P1 32K) x5 = 0.00244140625; 0.03125 (P1 16K) x4 = 0.125; 0.03125 (P3) x3 = 0.09375 -> raised to 0.125;
#   0.0625 (P1 64K) x2 = 0.125; 1 (P2) x1 = 1.
def test_comparisons_equal_the_hand_worked_numbers(found: outcomes.Outcomes) -> None:
    got = by_name(comparisons.evaluate(found, {"hybrid-disagree": fakeset.SECONDARY}))
    expected = {
        "P1 16K": (36, 6, 0, 0.03125, 0.125),
        "P1 32K": (36, 12, 0, 1 / 2048, 0.00244140625),
        "P1 64K": (36, 5, 0, 0.0625, 0.125),
        "P2 32K": (36, 3, 3, 1.0, 1.0),
        "P3 64K": (36, 6, 0, 0.03125, 0.125),
        "S1 64K": (10, 6, 0, 0.03125, None),
    }
    assert set(got) == set(expected)
    for name, (n, only_a, only_b, p, p_holm) in expected.items():
        r = got[name]
        assert (r.n, r.only_a, r.only_b) == (n, only_a, only_b), name
        assert r.p == pytest.approx(p) and (r.p_holm == pytest.approx(p_holm) if p_holm is not None else r.p_holm is None), name
        assert r.p == mcnemar_exact(only_a, only_b)


def test_verdicts_follow_the_rule_p_after_holm_below_0_05(found: outcomes.Outcomes) -> None:
    got = by_name(comparisons.evaluate(found, {"hybrid-disagree": fakeset.SECONDARY}))
    assert got["P1 32K"].verdict == "Margin-FTS5 beats floor"
    # significant before correction (0.03125 < 0.05), not after Holm (0.125): the rule says no
    assert got["P1 16K"].verdict == "no difference shown" and got["P3 64K"].verdict == "no difference shown" and got["P1 64K"].verdict == "no difference shown"
    assert got["P2 32K"].verdict == "no difference shown"
    # the secondary comparison is reported apart, uncorrected: 0.03125 < 0.05
    assert got["S1 64K"].verdict == "Margin-hybrid beats Margin-FTS5" and got["S1 64K"].spec.family == "secondary"


def test_a_significant_loss_reads_as_the_other_arm_winning(tmp_path: Path) -> None:
    fakeset.write(tmp_path, "floor", 1, fakeset.W32, fakeset.span((1, 13)))
    fakeset.write(tmp_path, "margin", 1, fakeset.W32, [])
    r = by_name(comparisons.evaluate(outcomes.load(tmp_path)))["P1 32K"]
    assert (r.only_a, r.only_b, r.net) == (0, 13, -13) and r.verdict == "floor beats Margin-FTS5"  # 2 * 1/2^13 x 5 = 0.0012


def test_a_comparison_that_was_not_run_stays_in_the_holm_family(tmp_path: Path) -> None:
    """Only P1 32K exists (12/0, p = 1/2048). Holm keeps m = 5: 5 x 1/2048 = 0.00244, not 1 x 1/2048."""
    fakeset.write(tmp_path, "floor", 1, fakeset.W32, fakeset.FLOOR[fakeset.W32])
    fakeset.write(tmp_path, "margin", 1, fakeset.W32, fakeset.MARGIN[fakeset.W32])
    got = by_name(comparisons.evaluate(outcomes.load(tmp_path)))
    assert got["P1 32K"].p_holm == pytest.approx(5 / 2048) and got["P3 64K"].verdict == "not run" and got["P3 64K"].n == 0


def test_interval_brackets_the_accuracy_difference_and_is_reproducible(found: outcomes.Outcomes) -> None:
    r = by_name(comparisons.evaluate(found))["P1 32K"]
    assert r.acc_a == pytest.approx(19 / 36) and r.acc_b == pytest.approx(7 / 36)  # point difference 12/36 = 0.3333
    assert r.interval is not None and r.interval.low <= 12 / 36 <= r.interval.high and r.interval.low > 0
    assert comparisons.evaluate(found)[1].interval == r.interval


# Recovery = (Margin - floor) / (oracle - floor), oracle = 24 right at 64K:
#   16K: floor 6, Margin 12 -> 6/18 = 0.33     32K: floor 7, Margin 19 -> 12/17 = 0.71     64K: floor 6, Margin 11 -> 5/18 = 0.28
@pytest.mark.parametrize("window,point", [(fakeset.W16, "0.33"), (fakeset.W32, "0.71"), (fakeset.W64, "0.28")])
def test_recovery_by_hand(found: outcomes.Outcomes, window: int, point: str) -> None:
    t = tables.triple(found, "margin", 1, window)
    assert len(t.qids) == 36
    got, span = tables.recovery_cells(t)
    assert got == point and span.startswith("[")
    assert f"| 1 | Margin-FTS5 | {window // 1024}K | 36 |" in tables.t2(found)


def test_t1_lists_every_arm_with_k_over_n(found: outcomes.Outcomes) -> None:
    text = tables.t1(found)
    # Mode 1 row for Margin-FTS5: 12/36 = 33.3%, 19/36 = 52.8%, 11/36 = 30.6%
    assert "| Margin-FTS5 | 33.3% (12/36) | 52.8% (19/36) | 30.6% (11/36) |" in text
    assert "| floor (no memory) | 16.7% (6/36) | 19.4% (7/36) | 16.7% (6/36) |" in text
    assert "oracle (Margin, evidence only)" in text and "66.7% (24/36)" in text and "oracle (paper prompt" in text and "### Mode 2" in text


def test_t3_per_type_rows_for_the_64k_cell(found: outcomes.Outcomes) -> None:
    text = tables.t3(found)
    block = text.split("### Mode 1, 64K")[1].split("###")[0]
    # q01-q06 knowledge-update: floor 0, Margin 0, oracle 0.  q07-q12 multi-session: 6, 6, 6.  q13-q18 assistant: floor 0, Margin q13-q17 = 5, oracle q13-q18 = 6.
    assert "| knowledge-update | 0/6 | 0/6 | 0/6 |" in block and "| multi-session | 6/6 | 6/6 | 6/6 |" in block and "| single-session-assistant | 0/6 | 5/6 | 6/6 |" in block
    assert "| temporal-reasoning | 0/6 | 0/6 | 0/6 |" in block  # q31-q36: oracle covers q07-q30 only


# T4 reads `evidence_live_at_question` from the result files (fakeset.live_at): Mode 1 at 16K q19-q36 live and q01-q18 folded, at 32K and 64K all 36 live; Mode 2 never live.
#   16K live (q19-q36, 18): floor q07-q12 hits none = 0.0%, Margin q01-q12 none = 0.0%, oracle q07-q30 hits q19-q30 = 12/18 = 66.7%; recovery (0-0)/(12-0) = 0.00
#   16K folded (q01-q18): floor 6/18 = 33.3%, Margin 12/18 = 66.7%, oracle q07-q18 = 12/18 = 66.7%; recovery (12-6)/(12-6) = 1.00
#   64K live (all 36): floor 6/36 = 16.7%, Margin q07-q17 = 11/36 = 30.6%, oracle 24/36 = 66.7%; recovery (11-6)/(24-6) = 5/18 = 0.28
#   Mode 2 32K folded (all 36): floor q07-q12+q19 = 7/36 = 19.4%, Margin 19/36 = 52.8%, oracle 66.7%; recovery (19-7)/(24-7) = 12/17 = 0.71
# (before S3b the same table split on a window-only proxy built from the questions file: the old 64K row 0.83 came from that stand-in, not from the result files)
def test_t4_splits_live_from_folded_by_the_result_field(found: outcomes.Outcomes) -> None:
    text = tables.t4(found)
    assert "| 1 | 16K | live | 18 | 0.0% | 0.0% | 66.7% | 0.00 |" in text
    assert "| 1 | 16K | folded | 18 | 33.3% | 66.7% | 66.7% | 1.00 |" in text
    assert "| 1 | 64K | live | 36 | 16.7% | 30.6% | 66.7% | 0.28 |" in text and "| 1 | 64K | folded |" not in text
    assert "| 2 | 32K | folded | 36 | 19.4% | 52.8% | 66.7% | 0.71 |" in text and "| 2 | 32K | live |" not in text


def test_t4_puts_results_without_the_field_under_not_measured(tmp_path: Path) -> None:
    for arm, window, right in (("floor", fakeset.W64, fakeset.FLOOR[fakeset.W64]), ("margin", fakeset.W64, fakeset.MARGIN[fakeset.W64]), ("oracle", fakeset.W64, fakeset.ORACLE64)):
        fakeset.write(tmp_path, arm, 1, window, right)  # an older-style result file: no evidence fields
    text = tables.t4(outcomes.load(tmp_path))
    assert "| 1 | 64K | not measured | 36 | 16.7% | 30.6% | 66.7% | 0.28 |" in text and "| live |" not in text


def test_t5_counts_searches_and_t6_the_minutes(found: outcomes.Outcomes) -> None:
    t5 = tables_cost.t5(found)
    assert "| Margin-FTS5 | 1 | 16K | 36 | 36/36 | 1.00 | 1.00 | 0 |" in t5 and "| floor (no memory) | 1 | 16K | 36 | 0/36 | 0.00 | 0.00 | 0 | 0/36 (-) |" in t5
    # evidence_tool: the odd questions of the margin cells were surfaced by search_chats (18 of 36), the even ones were not; paper-oracle files carry no field
    assert "| Margin-FTS5 | 1 | 16K | 36 | 36/36 | 1.00 | 1.00 | 0 | 18/36 (search_chats: 18) |" in t5 and "| oracle (paper prompt, dated; outside Margin) | 1 | 64K | 36 | 0/36 | 0.00 | 0.00 | 0 | not measured |" in t5
    t6 = tables_cost.t6(found)
    assert "| Margin-FTS5 | 1 | 16K | 36 | 1.00 | 0.50 | 0.0 | 0 | 0 |" in t6  # 60,000 ms feed and 30,000 ms ask per question = 1.00 and 0.50 minutes


def test_power_statement_reproduces_the_plan() -> None:
    text = power.render(36)
    assert "| 6 | 6/0: net 6 = 17 points of 36 | cannot |" in text and "| 10 | 9/1: net 8 = 22 points of 36 | 10/0: net 10 = 28 points of 36 |" in text
    assert "| 15 | 12/3: net 9 = 25 points of 36 |" in text and "| 20 | 15/5: net 10 = 28 points of 36 |" in text


def test_one_common_question_set_is_used_in_every_headline_table(tmp_path: Path) -> None:
    """A question missing from one arm is left out of EVERY arm's numbers, listed with the reason; it is never counted wrong (T1 to T4 and the comparisons)."""
    from margin_bench.e2e import report

    work = tmp_path / "work"
    fakeset.build(work)
    for tree in ("results", "judged"):
        (work / tree / "bg-off" / "mode1" / str(fakeset.W64) / "margin" / "q07.r1.json").unlink()  # the Margin 64K answer to q07 (floor and oracle got it right)
    (work / "failed" / "bg-off" / "mode1" / str(fakeset.W64) / "margin").mkdir(parents=True)
    (work / "failed" / "bg-off" / "mode1" / str(fakeset.W64) / "margin" / "q07.r1.json").write_text('{"qid": "q07", "attempts": ["x", "y"]}', encoding="utf-8")
    files = report.build(outcomes.load(work), fakeset.SECONDARY, None, fakeset.W64)
    # q07 is out of every cell of every arm (35 questions each): floor q08-q12 (+q19 at 32K), Margin q01-q12 / ... / q08-q17, oracle q08-q30 = 23
    assert "| floor (no memory) | 14.3% (5/35) | 17.1% (6/35) | 14.3% (5/35) |" in files["T1.md"]
    assert "| Margin-FTS5 | 31.4% (11/35) | 51.4% (18/35) | 28.6% (10/35) |" in files["T1.md"] and "66.7% (24/36)" not in files["T1.md"] and "65.7% (23/35)" in files["T1.md"]
    assert "| 1 | 64K | live | 35 |" in files["T4.md"] and "| 1 | 64K | live | 36 |" not in files["T4.md"]
    assert "| P1 64K | Margin-FTS5 | floor | 35 |" in files["comparisons.md"]
    assert "q07" in files["failures.md"] and "failed twice" in files["failures.md"] and "margin" in files["failures.md"]


def test_a_judge_error_verdict_is_left_out_and_counted(tmp_path: Path) -> None:
    fakeset.write(tmp_path, "floor", 1, fakeset.W16, [7])
    verdict = tmp_path / "judged" / "bg-off" / "mode1" / str(fakeset.W16) / "floor" / "q07.r1.json"
    verdict.write_text('{"question_id": "q07", "path": "error", "error": "empty reply", "official": false, "strict": false}', encoding="utf-8")
    got = outcomes.load(tmp_path)
    assert "q07" not in got.get(("floor", 1, fakeset.W16)) and got.judge_errors[("floor", 1, fakeset.W16)] == ["q07"] and len(got.get(("floor", 1, fakeset.W16))) == 35


def test_t2_prints_the_gap_and_says_too_small_to_say_below_the_minimum(found: outcomes.Outcomes) -> None:
    t = tables.Triple(("a", "b", "c", "d"), (True,) * 4, (False,) * 4, (True, False, False, False))
    assert tables.recovery_cells(t) == ("too small to say", "-")
    assert tables.recovery_cells(t, min_gap=1)[0] == "4.00"
    text = tables.t2(found)
    assert "| gap (oracle - floor, questions) |" in text and "| 18 |" in text and "| too small to say | - |" not in text
    assert "| too small to say | - | 18 |" in tables.t2(found, min_gap=19)  # the 16K and 64K gaps are 18: below 19, no number
