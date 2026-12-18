"""`python -m margin_bench.e2e.handlabel export`, then the owner's labels read back through `report --hand-labels` (the round trip)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from margin_bench.e2e import fakeset, handlabel, report
from margin_bench.e2e.testing import TINY


def fake_questions(path: Path) -> Path:
    rows = [{"question_id": fakeset.qid(i), "question_type": fakeset.qtype(i), "question": f"question {i}?", "question_date": "2024/02/01 (Thu) 10:00", "answer": f"gold {i}",
             "haystack_session_ids": ["s"], "haystack_dates": ["2024/01/01 (Mon) 09:00"], "answer_session_ids": ["s"], "haystack_sessions": [[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]]}
            for i in range(1, 37)]
    path.write_text(json.dumps(rows), encoding="utf-8")
    return path


@pytest.fixture
def work(tmp_path: Path) -> Path:
    fakeset.build(tmp_path / "work")
    return tmp_path / "work"


def test_export_writes_the_files_with_the_judge_verdict_hidden(work: Path, tmp_path: Path) -> None:
    out = tmp_path / "hand"
    assert handlabel.main(["export", "--work", str(work), "--questions", str(fake_questions(tmp_path / "q.json")), "--out", str(out), "--n", "12"]) == 0
    assert {p.name for p in out.iterdir()} == {"sample-blind.jsonl", "sample-sheet.md", "labels-template.csv", "sample-key.json"}
    blind = [json.loads(line) for line in (out / "sample-blind.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(blind) == 12 and all(set(b) == {"id", "question_type", "question", "gold_answer", "model_answer"} for b in blind)
    assert all(b["gold_answer"].startswith("gold ") and b["model_answer"].startswith("answer ") for b in blind)
    text = (out / "sample-sheet.md").read_text(encoding="utf-8") + (out / "sample-blind.jsonl").read_text(encoding="utf-8")
    assert "official" not in text and "margin" not in text.lower() and "floor" not in text.lower()  # no judge label, no arm
    assert len(list(csv.reader((out / "labels-template.csv").open(encoding="utf-8")))) == 13


def test_all_exports_every_judged_answer(work: Path, tmp_path: Path) -> None:
    out = tmp_path / "hand"
    handlabel.main(["export", "--work", str(work), "--questions", str(fake_questions(tmp_path / "q.json")), "--out", str(out), "--all"])
    assert len((out / "sample-blind.jsonl").read_text(encoding="utf-8").splitlines()) == 36 * 10  # 10 cells of 36 questions in the fake set


def test_round_trip_the_owners_labels_come_back_through_the_report(work: Path, tmp_path: Path) -> None:
    out = tmp_path / "hand"
    handlabel.main(["export", "--work", str(work), "--questions", str(fake_questions(tmp_path / "q.json")), "--out", str(out), "--n", "10"])
    key = json.loads((out / "sample-key.json").read_text(encoding="utf-8"))
    with (out / "labels.csv").open("w", encoding="utf-8", newline="") as handle:  # an owner who agrees with the judge on all but one
        writer = csv.writer(handle)
        writer.writerow(["id", "label"])
        flip = sorted(key)[0]
        for sid in sorted(key):
            writer.writerow([sid, "yes" if key[sid]["official"] != (sid == flip) else "no"])
    secondary = tmp_path / "secondary.json"
    secondary.write_text(json.dumps({"ids": sorted(fakeset.SECONDARY)}), encoding="utf-8")
    assert report.main(["--work", str(work), "--out", str(tmp_path / "rep"), "--secondary", str(secondary), "--hand-labels", str(out)]) == 0
    t7 = (tmp_path / "rep" / "T7.md").read_text(encoding="utf-8")
    assert "judge trusted: agreement 9/10" in t7


def test_an_empty_work_folder_is_refused(tmp_path: Path) -> None:
    (tmp_path / "w").mkdir()
    with pytest.raises(SystemExit, match="no judged answers"):
        handlabel.main(["export", "--work", str(tmp_path / "w"), "--questions", str(TINY), "--out", str(tmp_path / "o")])
