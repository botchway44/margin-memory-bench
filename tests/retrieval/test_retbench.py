"""The retrieval benchmark's loader, scores and arms, on a 5-question invented file whose numbers are worked out by hand in the comments (C-434).

The scoring rules are the official LongMemEval ones (src/retrieval/eval_utils.py): recall_any, all-or-nothing recall_all, ndcg_any; abstention
questions and questions with no evidence on a user turn are not scored; a session listed twice is two documents.
"""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

import pytest

from margin_bench.retrieval import data_dir
from margin_bench.retrieval.arms import Fts5Arm, OfficialBm25Arm, complete
from margin_bench.retrieval.evaluate import report
from margin_bench.retrieval.longmemeval import DatasetError, Question, load, parse, stream
from margin_bench.retrieval.scoring import mean, ndcg_any, recall_all, recall_any, reciprocal_rank

TINY = Path(__file__).resolve().parents[1] / "fixtures" / "lme_tiny.json"


def questions() -> dict[str, Question]:
    return {q.id: q for q in load(TINY)}


def raw() -> list[dict[str, object]]:
    data: object = json.loads(TINY.read_text(encoding="utf-8"))
    assert isinstance(data, list)
    return [item for item in data if isinstance(item, dict)]


# ---- loader ----------------------------------------------------------------------------------------------------------------------------


def test_loads_every_question_with_its_sessions_and_gold() -> None:
    qs = questions()
    assert list(qs) == ["q1", "q2", "q3", "q4_abs", "q5"]
    q1 = qs["q1"]
    assert q1.type == "single-session-user" and q1.text == "What degree did I graduate with?"
    assert [s.id for s in q1.sessions] == ["answer_s1", "s2", "s3"]
    assert q1.gold == frozenset({"answer_s1"})
    assert qs["q3"].gold == frozenset({"answer_s7", "answer_s9"})
    assert q1.sessions[0].turns[0].has_answer is True
    assert q1.sessions[0].turns[1].has_answer is False  # a turn with no flag is not evidence


def test_a_session_is_one_document_role_by_role() -> None:
    assert questions()["q1"].sessions[0].text() == "user: I graduated with a degree in Business Administration.\nassistant: Congratulations."


def test_which_questions_the_official_script_scores() -> None:
    qs = questions()
    assert [i for i, q in qs.items() if q.paper_scored()] == ["q1", "q2", "q3"]
    assert qs["q4_abs"].abstention and not qs["q4_abs"].paper_scored()  # abstention is left out
    assert not qs["q5"].user_evidence() and not qs["q5"].paper_scored()  # evidence only in an assistant turn: left out (the paper does this too)
    assert qs["q1"].paper_gold() == frozenset({"answer_s1"})
    assert qs["q5"].paper_gold() == frozenset()


def test_a_session_listed_twice_stays_two_documents() -> None:
    items = raw()
    first = items[0]
    ids, dates, chats = first["haystack_session_ids"], first["haystack_dates"], first["haystack_sessions"]
    assert isinstance(ids, list) and isinstance(dates, list) and isinstance(chats, list)
    first["haystack_session_ids"] = [*ids, "s2"]
    first["haystack_dates"] = [*dates, dates[1]]
    first["haystack_sessions"] = [*chats, chats[1]]
    q = parse(json.dumps(items))[0]
    assert [s.id for s in q.sessions] == ["answer_s1", "s2", "s3", "s2"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda q: q.pop("answer_session_ids"), "answer_session_ids"),
        (lambda q: q.update(answer_session_ids=[]), "no answer_session_ids"),
        (lambda q: q.update(answer_session_ids=["nope"]), "not in the haystack"),
        (lambda q: q.update(haystack_dates=["only one"]), "same length"),
        (lambda q: q.update(question=7), "'question' must be text"),
    ],
)
def test_a_file_that_is_not_longmemeval_shaped_is_an_error(change, message: str) -> None:
    items = raw()
    change(items[0])
    with pytest.raises(DatasetError, match=message):
        parse(json.dumps(items))


def test_not_a_list_and_repeated_question_ids_are_errors() -> None:
    with pytest.raises(DatasetError, match="list of questions"):
        parse("{}")
    items = raw()
    items[1]["question_id"] = "q1"
    with pytest.raises(DatasetError, match="appears twice"):
        parse(json.dumps(items))


# ---- scores, worked by hand -------------------------------------------------------------------------------------------------------------
# Scored questions and the full ranking of their corpus (best first):
#   q1 gold {answer_s1}              [answer_s1, s2, s3]          gold at rank 1
#   q2 gold {answer_s5}              [s4, s6, answer_s5]          gold at rank 3
#   q3 gold {answer_s7, answer_s9}   [answer_s7, s8, answer_s9]   gold at ranks 1 and 3
# k = 3 : every gold is inside                    -> recall_any 1, recall_all 1 for all three
# k = 2 : q1 any 1 all 1;  q2 any 0 all 0;  q3 any 1 all 0 (answer_s9 is at rank 3)  -> any 2/3, all 1/3     (recall_all is all or nothing)
# k = 1 : q1 1/1;  q2 0/0;  q3 any 1 all 0                                           -> any 2/3, all 1/3
# rr@3  : 1, 1/3, 1  -> mean 7/9
# ndcg@3: q1 1;  q2 1/log2(3) (gold at rank 3, ideal has it first);  q3 (1 + 1/log2(3)) / (1 + 1)
RANKINGS = {
    "q1": ["answer_s1", "s2", "s3"],
    "q2": ["s4", "s6", "answer_s5"],
    "q3": ["answer_s7", "s8", "answer_s9"],
}


def scored() -> list[tuple[str, frozenset[str]]]:
    return [(i, questions()[i].paper_gold()) for i in RANKINGS]


def test_recall_any_and_all_or_nothing_recall_all() -> None:
    assert mean([recall_any(RANKINGS[i], g, 3) for i, g in scored()]) == 1
    assert mean([recall_all(RANKINGS[i], g, 3) for i, g in scored()]) == 1
    assert mean([recall_any(RANKINGS[i], g, 2) for i, g in scored()]) == Fraction(2, 3)
    assert mean([recall_all(RANKINGS[i], g, 2) for i, g in scored()]) == Fraction(1, 3)  # q3 has only one of its two gold sessions
    assert mean([recall_all(RANKINGS[i], g, 1) for i, g in scored()]) == Fraction(1, 3)


def test_reciprocal_rank() -> None:
    assert mean([reciprocal_rank(RANKINGS[i], g, 3) for i, g in scored()]) == Fraction(7, 9)


def test_ndcg_equals_the_hand_worked_values() -> None:
    third = 1 / math.log2(3)
    assert ndcg_any(RANKINGS["q1"], questions()["q1"].paper_gold(), 3) == pytest.approx(1.0)
    assert ndcg_any(RANKINGS["q2"], questions()["q2"].paper_gold(), 3) == pytest.approx(third)
    assert ndcg_any(RANKINGS["q3"], questions()["q3"].paper_gold(), 3) == pytest.approx((1 + third) / 2)


def test_gold_just_outside_the_cut_is_a_miss_and_just_inside_is_a_hit() -> None:
    ranked = [f"x{i}" for i in range(1, 8)] + ["g"]  # g is at rank 8
    assert recall_any(ranked, frozenset({"g"}), 8) == 1 and reciprocal_rank(ranked, frozenset({"g"}), 8) == Fraction(1, 8)
    assert recall_any(ranked, frozenset({"g"}), 7) == 0 and reciprocal_rank(ranked, frozenset({"g"}), 7) == 0


def test_bad_input_is_refused_not_scored() -> None:
    with pytest.raises(ValueError):
        recall_any(["a"], frozenset({"a"}), 0)
    with pytest.raises(ValueError):
        recall_all(["a"], frozenset(), 8)
    with pytest.raises(ValueError):
        mean([])


def test_the_data_folder_comes_from_the_environment_or_the_home_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MARGIN_BENCH_DATA", str(tmp_path))
    assert data_dir() == tmp_path
    monkeypatch.delenv("MARGIN_BENCH_DATA")
    assert data_dir() == Path.home() / "margin-bench-data"


# ---- arms ------------------------------------------------------------------------------------------------------------------------------


def test_complete_puts_the_matches_first_then_the_rest_in_corpus_order() -> None:
    assert complete([3, 1], 5) == [3, 1, 0, 2, 4]
    assert complete([], 3) == [0, 1, 2]


@pytest.mark.needs_margin
def test_every_arm_returns_every_document_and_ranks_the_asked_words_first() -> None:
    q = questions()["q1"]
    for arm in (Fts5Arm("user"), Fts5Arm("both"), OfficialBm25Arm()):
        arm.index(q)
        ranked = arm.rank(q)
        assert sorted(ranked) == sorted(s.id for s in q.sessions)  # complete: nothing lost, nothing added
        assert ranked[0] == "answer_s1", arm.name
        assert arm.rank(q) == ranked  # the same twice


@pytest.mark.needs_margin
def test_a_repeated_session_takes_two_places_in_the_ranking() -> None:
    items = raw()
    first = items[0]
    ids, dates, chats = first["haystack_session_ids"], first["haystack_dates"], first["haystack_sessions"]
    assert isinstance(ids, list) and isinstance(dates, list) and isinstance(chats, list)
    filler = [[{"role": "user", "content": f"Tell me joke number {n}."}] for n in range(5)]  # keeps "degree" rare enough for a positive BM25 weight
    first["haystack_session_ids"] = [*ids, "answer_s1", *[f"f{n}" for n in range(5)]]
    first["haystack_dates"] = [*dates, dates[0], *[dates[0]] * 5]
    first["haystack_sessions"] = [*chats, chats[0], *filler]
    q = parse(json.dumps(items))[0]
    for arm in (Fts5Arm("user"), OfficialBm25Arm()):
        arm.index(q)
        ranked = arm.rank(q)
        assert ranked[:2] == ["answer_s1", "answer_s1"] and len(ranked) == 9, arm.name


@pytest.mark.needs_margin
def test_the_user_only_arm_cannot_see_what_only_the_assistant_said() -> None:
    q = questions()["q5"]  # the answer ("tile museum") is in the assistant's turn
    user_only, both = Fts5Arm("user"), Fts5Arm("both")
    user_only.index(q)
    both.index(q)
    assert both.rank(q)[0] == "answer_s12"
    assert user_only._index.search("tile museum", q.id, 5) == []  # nothing about the tile museum is in the user-only index
    assert [h["key"] for h in both._index.search("tile museum", q.id, 5)] == ["0"]


@pytest.mark.needs_margin
def test_the_report_names_what_it_left_out_and_is_repeatable() -> None:
    text = report(Fts5Arm("user"), list(questions().values()), timing=False)
    assert "scored 3 of 5; left out like the paper: 1 abstention, 1 with no evidence on a user turn" in text
    assert text == report(Fts5Arm("user"), list(questions().values()), timing=False)  # without the timing line the report is identical


# ---- streaming reader ------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("chunk", [1, 7, 64, 1000, 1 << 20])
def test_stream_gives_exactly_what_load_gives_at_any_chunk_size(chunk: int) -> None:
    assert list(stream(TINY, chunk=chunk)) == load(TINY)  # a chunk of 1 character cuts every token, string and number in half somewhere


def test_stream_refuses_what_parse_refuses(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    with pytest.raises(DatasetError, match="list of questions"):
        list(stream(bad))
    items = raw()
    items[1]["question_id"] = "q1"
    twice = tmp_path / "twice.json"
    twice.write_text(json.dumps(items), encoding="utf-8")
    with pytest.raises(DatasetError, match="appears twice"):
        list(stream(twice))
    cut = tmp_path / "cut.json"
    cut.write_text(TINY.read_text(encoding="utf-8")[:-40], encoding="utf-8")  # the file ends in the middle of the last question
    with pytest.raises(json.JSONDecodeError):
        list(stream(cut, chunk=16))
