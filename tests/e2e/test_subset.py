"""The question subsets: the draw rule, the committed id files, and the derivation of the secondary list (C-434, slice S3)."""

from __future__ import annotations

import gzip
import json
import random
from collections import Counter
from pathlib import Path

import pytest

from margin_bench.e2e import subset
from margin_bench.e2e.jsonx import as_dict, as_list, as_str, parse_object
from margin_bench.retrieval import data_dir

FIXTURES = Path(subset.__file__).resolve().parent / "fixtures"
TYPES = ("knowledge-update", "multi-session", "single-session-assistant", "single-session-preference", "single-session-user", "temporal-reasoning")


def fake_pairs() -> list[tuple[str, str]]:
    """Six types with 10 to 15 questions each; the ids of every third question of a type end `_abs`, and they are NOT drawn separately."""
    out: list[tuple[str, str]] = []
    for t, name in enumerate(TYPES):
        for i in range(10 + t):
            out.append((f"{name[:3]}{t}{i:02d}" + ("_abs" if i % 3 == 0 else ""), name))
    return out


def test_draw_gives_six_per_type_and_nothing_else() -> None:
    drawn = subset.draw(fake_pairs())
    assert list(drawn) == sorted(TYPES)
    assert all(len(ids) == 6 and len(set(ids)) == 6 and ids == sorted(ids) for ids in drawn.values())
    by_id = dict(fake_pairs())
    assert all(by_id[i] == name for name, ids in drawn.items() for i in ids)  # an id is drawn only from its own type
    assert sum(len(v) for v in drawn.values()) == 36


def test_draw_follows_the_stated_rule_exactly() -> None:
    """The rule: per type, sorted ids, a fresh Random(20261217).sample(ids, 6)."""
    pairs = fake_pairs()
    drawn = subset.draw(list(reversed(pairs)))  # the input order must not matter: the ids are sorted first
    for name in TYPES:
        ids = sorted(i for i, t in pairs if t == name)
        assert drawn[name] == sorted(random.Random(20261217).sample(ids, 6))
    assert subset.draw(pairs) == drawn  # and the same input twice gives the same draw


def test_abstention_questions_stay_at_their_natural_share() -> None:
    pairs = fake_pairs()
    drawn = subset.draw(pairs)
    ids = [i for group in drawn.values() for i in group]
    assert any(i.endswith("_abs") for i in ids) and any(not i.endswith("_abs") for i in ids)  # no separate stratum: both kinds come out of the same draw
    # they are drawn with the rest: nothing forces a fixed number (an `_abs` id is just an id in its type)
    for name in TYPES:
        pool = sorted(i for i, t in pairs if t == name)
        assert set(drawn[name]) <= set(pool)


def test_a_type_with_too_few_questions_is_an_error() -> None:
    with pytest.raises(subset.SubsetError):
        subset.draw([("a", "x"), ("b", "x")], per_type=6)


def test_main_subset_from_a_dataset_file_and_the_check_flag(tmp_path: Path) -> None:
    raw = []
    for qid, qtype in fake_pairs():
        raw.append({"question_id": qid, "question_type": qtype, "question": "q?", "question_date": "2024/01/01 (Mon) 09:00", "answer": "a", "haystack_session_ids": ["s1"],
                    "haystack_dates": ["2024/01/01 (Mon) 09:00"], "answer_session_ids": ["s1"], "haystack_sessions": [[{"role": "user", "content": "x", "has_answer": True}]]})
    data = tmp_path / "data.json"
    data.write_text(json.dumps(raw), encoding="utf-8")
    out = tmp_path / "subset.json"
    assert subset.main(["--dataset", str(data), "--out", str(out)]) == 0
    saved = parse_object(out.read_text(encoding="utf-8"), "subset")
    assert saved["questions_in_dataset"] == len(raw) and len(as_list(saved["ids"], "ids")) == 36
    assert [as_str(i, "id") for i in as_list(saved["ids"], "ids")] == sorted(i for g in subset.draw(fake_pairs()).values() for i in g)
    assert Counter(len(as_list(v, "v")) for v in as_dict(saved["by_type"], "by_type").values()) == {6: 6}
    assert subset.main(["--dataset", str(data), "--out", str(out), "--check"]) == 0
    saved["ids"] = [*as_list(saved["ids"], "ids")[:-1], "tampered"]
    out.write_text(json.dumps(saved), encoding="utf-8")
    assert subset.main(["--dataset", str(data), "--out", str(out), "--check"]) == 1


def score_row(arm: str, qid: str, value: float) -> dict[str, object]:
    return {"arm": arm, "id": qid, "type": "x", "any": {"8": 1.0}, "all": {"8": value, "3": 1.0 - value}, "ndcg": {"8": 0.5}}


def test_secondary_subset_is_where_hybrid_and_fts5_disagree_on_recall_all_at_8(tmp_path: Path) -> None:
    base, other = "R0 FTS5 (user turns, as the paper indexes)", "R2 hybrid (FTS5 + dense bge-small, RRF)"
    # a: both 1 (agree), b: hybrid wins, c: hybrid loses, d: both 0 (agree), e: hybrid wins, f: a different arm that must be ignored
    values = {"a": (1.0, 1.0), "b": (0.0, 1.0), "c": (1.0, 0.0), "d": (0.0, 0.0), "e": (0.0, 1.0)}
    rows = [score_row(base, q, v[0]) for q, v in values.items()] + [score_row(other, q, v[1]) for q, v in values.items()]
    rows += [score_row("R1 dense (bge-small)", q, 0.0) for q in values] + [score_row("R2 hybrid (FTS5 + dense nomic, RRF)", q, 1.0) for q in values]
    path = tmp_path / "scores.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("".join(json.dumps(r) + "\n" for r in rows))
    found = subset.secondary_subset(path)
    assert found["hybrid_wins"] == ["b", "e"] and found["hybrid_losses"] == ["c"] and found["ids"] == ["b", "c", "e"] and found["scored_questions"] == 5


def committed(name: str) -> dict[str, object]:
    return parse_object((FIXTURES / name).read_text(encoding="utf-8"), name)


def test_committed_main_subset_has_six_per_type_and_the_dataset_checksum() -> None:
    saved = committed("subset-36.json")
    by_type = {k: [as_str(i, "id") for i in as_list(v, k)] for k, v in as_dict(saved["by_type"], "by_type").items()}
    assert sorted(by_type) == sorted(TYPES) and all(len(v) == 6 and len(set(v)) == 6 for v in by_type.values())
    ids = [as_str(i, "id") for i in as_list(saved["ids"], "ids")]
    assert ids == sorted(i for g in by_type.values() for i in g) and len(ids) == 36 == len(set(ids))
    assert saved["seed"] == 20261217 and saved["per_type"] == 6 and saved["questions_in_dataset"] == 500 and saved["abstention_in_dataset"] == 30
    assert saved["dataset_sha256"] == "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"  # the plan's section 10 checksum of longmemeval_s_cleaned.json
    assert saved["abstention_ids"] == [i for i in ids if i.endswith("_abs")]


def test_committed_secondary_subset_is_the_28_questions_of_the_retrieval_readme() -> None:
    saved = committed("subset-hybrid-disagree.json")
    wins, losses = (as_list(saved[k], k) for k in ("hybrid_wins", "hybrid_losses"))
    assert (len(wins), len(losses)) == (27, 1)  # docs/results/retrieval-compare-2026-12-17/README.md: recall_all +6.2 points, 27 wins / 1 loss
    ids = [as_str(i, "id") for i in as_list(saved["ids"], "ids")]
    assert len(ids) == 28 == len(set(ids)) and ids == sorted(ids) and not any(i.endswith("_abs") for i in ids)  # retrieval scored no abstention question


def test_committed_main_subset_matches_a_fresh_draw_when_the_dataset_is_here() -> None:
    data = data_dir() / "longmemeval" / "longmemeval_s_cleaned.json"
    if not data.is_file():
        pytest.skip("the dataset is outside git (MARGIN_BENCH_DATA, default ~/margin-bench-data); the reproduction check runs where it is")
    assert subset.main(["--dataset", str(data), "--out", str(FIXTURES / "subset-36.json"), "--check"]) == 0
