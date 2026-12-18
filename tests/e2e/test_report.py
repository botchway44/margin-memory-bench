"""`python -m margin_bench.e2e.report` end to end over the fake result set: the files it writes and what is in them (C-434, slice S3)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from margin_bench.e2e import fakeset, report

FILES = {"comparisons.md", "power.md", "T1.md", "T2.md", "T3.md", "T4.md", "T5.md", "T6.md", "T7.md", "failures.md", "report.md"}


@pytest.fixture
def work(tmp_path: Path) -> Path:
    fakeset.build(tmp_path / "work")
    return tmp_path / "work"


def test_report_writes_every_table_and_the_combined_page(work: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    secondary = tmp_path / "secondary.json"
    secondary.write_text(json.dumps({"ids": sorted(fakeset.SECONDARY)}), encoding="utf-8")
    assert report.main(["--work", str(work), "--out", str(out), "--secondary", str(secondary)]) == 0
    assert {p.name for p in out.iterdir()} == FILES
    combined = (out / "report.md").read_text(encoding="utf-8")
    assert all((out / name).read_text(encoding="utf-8").strip() in combined for name in FILES - {"report.md"})
    comparisons = (out / "comparisons.md").read_text(encoding="utf-8")
    assert "| P1 32K | Margin-FTS5 | floor | 36 | 52.8% | 19.4% | 12 | 0 | +12 | 0.0005 | 0.0024 |" in comparisons and "Margin-FTS5 beats floor" in comparisons
    assert "S1 64K (secondary: selected, not representative; no correction) | Margin-hybrid | Margin-FTS5 | 10 |" in comparisons
    # T4 from the result files' `evidence_live_at_question`: at 16K q01-q18 are folded and q19-q36 live; at 32K and 64K all 36 are live
    t4 = (out / "T4.md").read_text(encoding="utf-8")
    assert "| 1 | 16K | live | 18 |" in t4 and "| 1 | 16K | folded | 18 |" in t4 and "| 1 | 64K | live | 36 |" in t4 and "| 1 | 16K | live | 18 | 0.0% | 0.0% | 66.7% | 0.00 |" in t4


def test_report_without_hand_labels_says_which_table_it_cannot_make(work: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert report.main(["--work", str(work), "--out", str(out)]) == 0
    assert "| 1 | 16K | live | 18 |" in (out / "T4.md").read_text(encoding="utf-8")  # T4 needs no questions file any more
    assert "agreement not computed" in (out / "T7.md").read_text(encoding="utf-8")


def test_report_of_an_empty_work_folder_is_honest_not_a_crash(tmp_path: Path) -> None:
    out = tmp_path / "out"
    (tmp_path / "work").mkdir()
    assert report.main(["--work", str(tmp_path / "work"), "--out", str(out)]) == 0
    text = (out / "report.md").read_text(encoding="utf-8")
    assert text.count("| not run |") == 6 and "No results yet." in text and "No Margin results yet." in text


def test_the_committed_secondary_list_is_the_default() -> None:
    assert len(report.read_ids(report.DEFAULT_SECONDARY)) == 28
