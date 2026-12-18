"""The hand-label flow: blind stratified export, reading labels back, agreement and kappa against hand-worked numbers (C-434, slice S2)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from margin_bench.e2e.jsonx import ShapeError
from margin_bench.e2e.judge import agreement, handlabel
from margin_bench.e2e.judge.agreement import Pair, compare, kappa
from margin_bench.e2e.judge.handlabel import Judged


def rows() -> list[Judged]:
    out: list[Judged] = []
    for qtype in ("multi-session", "temporal-reasoning", "knowledge-update"):
        for arm in ("floor", "fts5"):
            for k in range(10):
                out.append(Judged(f"{qtype[:3]}{k}", arm, qtype, f"question {qtype} {k}", f"gold {k}", f"answer {arm} {k}", k % 2 == 0, k % 3 == 0))
    return out


def test_sample_is_seeded_and_balanced_over_type_and_arm() -> None:
    a, b = handlabel.stratified_sample(rows(), 12, 7), handlabel.stratified_sample(rows(), 12, 7)
    assert [r.sample_id for r in a] == [r.sample_id for r in b]
    assert [r.sample_id for r in a] != [r.sample_id for r in handlabel.stratified_sample(rows(), 12, 8)]
    counts: dict[tuple[str, str], int] = {}
    for r in a:
        counts[(r.question_type, r.arm)] = counts.get((r.question_type, r.arm), 0) + 1
    assert len(counts) == 6 and set(counts.values()) == {2}  # 12 draws over 6 strata: exactly 2 each
    assert len({r.sample_id for r in a}) == 12
    assert len(handlabel.stratified_sample(rows()[:5], 40, 7)) == 5  # fewer answers than the sample size: all of them


def test_blind_export_shows_no_label_no_arm(tmp_path: Path) -> None:
    sample = handlabel.export_sample(rows(), tmp_path, 12, 7)
    lines = [json.loads(line) for line in (tmp_path / "sample-blind.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 12
    for line in lines:
        assert set(line) == {"id", "question_type", "question", "gold_answer", "model_answer"}
    sheet = (tmp_path / "sample-sheet.md").read_text(encoding="utf-8")
    blind = (tmp_path / "sample-blind.jsonl").read_text(encoding="utf-8")
    for text in (sheet, blind):
        assert "official" not in text and "strict" not in text
    assert all(f"answer {r.arm} {r.question_id[3:]}" in sheet for r in sample)  # the answer text is there; the arm is not a field
    assert "arm" not in {key for line in lines for key in line}
    with (tmp_path / "labels-template.csv").open(encoding="utf-8", newline="") as handle:
        template = list(csv.reader(handle))
    assert template[0] == ["id", "label"] and all(row[1] == "" for row in template[1:]) and len(template) == 13
    key = handlabel.read_key(tmp_path / "sample-key.json")
    assert set(key) == {line["id"] for line in lines}


def test_reading_labels_back(tmp_path: Path) -> None:
    ids = ["h1", "h2", "h3"]
    path = tmp_path / "labels.csv"
    path.write_text("id,label\nh1,Yes\nh2,n\nh3,TRUE\n", encoding="utf-8")
    assert handlabel.read_labels(path, ids) == {"h1": True, "h2": False, "h3": True}
    path.write_text("id,label\nh1,yes\nh2,\nh9,no\nh3,maybe\n", encoding="utf-8")
    with pytest.raises(ShapeError) as raised:
        handlabel.read_labels(path, ids)
    assert "h2: label '' is not yes or no" in str(raised.value) and "h9: not in the sample" in str(raised.value) and "h3: label 'maybe'" in str(raised.value)


# Ten answers, worked by hand. owner / judge: A1 yy, A2 yy, A3 nn, A4 y,n  B5 nn, B6 n,y, B7 yy, B8 nn, B9 yy, B10 nn
TEN = [("A", True, True), ("A", True, True), ("A", False, False), ("A", True, False), ("B", False, False), ("B", False, True), ("B", True, True), ("B", False, False), ("B", True, True), ("B", False, False)]


def test_agreement_and_kappa_equal_the_hand_worked_values() -> None:
    result = compare([Pair(*t) for t in TEN])
    # agree on 8 of 10 = 0.8; owner yes 5/10, judge yes 5/10, chance agreement 0.5*0.5 + 0.5*0.5 = 0.5; kappa = (0.8 - 0.5) / (1 - 0.5) = 0.6
    assert (result.n, result.agree, result.agreement) == (10, 8, 0.8)
    assert result.kappa == pytest.approx(0.6)
    assert result.confusion == {"yy": 4, "yn": 1, "ny": 1, "nn": 4}
    assert result.per_type == {"A": {"yy": 2, "yn": 1, "ny": 0, "nn": 1}, "B": {"yy": 2, "yn": 0, "ny": 1, "nn": 3}}
    assert not result.trusted and result.verdict_line().startswith("judge NOT trusted")


def test_threshold_is_ninety_percent_exactly() -> None:
    nine = [Pair(*t) for t in [*TEN[:5], ("B", False, False), *TEN[6:]]]  # row 6 now agrees: 9 of 10
    result = compare(nine)
    assert result.agree == 9 and result.trusted and result.verdict_line().startswith("judge trusted")
    assert result.kappa == pytest.approx(0.8)  # judge yes 4/10: chance 0.5*0.4 + 0.5*0.6 = 0.5; (0.9 - 0.5) / 0.5
    forty = [Pair("A", True, True)] * 36 + [Pair("A", True, False)] * 4
    assert compare(forty).trusted  # 36 of 40
    assert not compare([Pair("A", True, True)] * 35 + [Pair("A", True, False)] * 5).trusted  # 35 of 40
    assert kappa([Pair("A", True, True)] * 3) == 1.0 and kappa([Pair("A", True, False)] * 3) == 0.0 and kappa([]) == 0.0


def test_full_report_from_export_to_verdict(tmp_path: Path) -> None:
    sample = handlabel.export_sample(rows(), tmp_path, 10, 3)
    labels = {r.sample_id: r.official for r in sample}  # an owner who agrees with the judge on everything
    key = handlabel.read_key(tmp_path / "sample-key.json")
    text = agreement.render(labels, key)
    assert "## official label" in text and "## strict label" in text and "judge trusted: agreement 10/10" in text
    first = sample[0].sample_id
    labels[first] = not labels[first]
    assert agreement.compare(agreement.pairs_from(labels, key, "official")).agree == 9
