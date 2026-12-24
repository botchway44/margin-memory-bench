"""Lost in the Middle, counterfactual variant, end to end: the converter, the shared feed, and the judge-free scorer. Offline: a synthetic NaturalQuestions-shaped dataset, the fake margin-cli, no model."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from margin_bench.e2e import arms, feed, paths, phases, score
from margin_bench.e2e.results import Key, ResultStore
from margin_bench.longctx import convert_litm as conv
from margin_bench.retrieval.longmemeval import Question, parse

from .fakecli_helpers import commands, drive

FIRST = ["Alice", "Boris", "Chen", "Dara", "Emil", "Fatou", "Goran", "Hana", "Ivo", "Jun", "Kofi", "Lena", "Mira", "Nico", "Olga", "Pavel", "Quinn", "Rosa", "Sven", "Tara"]
LAST = ["Adler", "Brandt", "Cole", "Diaz", "Eriksen", "Ford", "Gray", "Hale"]


def raw(i: int, answer: str | None = None, in_gold: bool = True) -> conv.Raw:
    name = answer if answer is not None else f"{FIRST[i % 20]} {LAST[(i // 20) % 8]}"
    gold_text = f"Report {i}. The winner of contest number {i} was {name}, who then retired to a quiet farm. Contest {i} was held in a hall." if in_gold else f"Report {i}. Nobody won contest {i}."
    negatives = tuple((f"Topic {i} {k}", f"Passage {k} about topic {i}: weather and farms. " + ("The winner was someone else. " if k == 3 else "") + f"Serial {i}-{k}.") for k in range(19))
    return conv.Raw(i, f"who won contest number {i}", (name,), (f"Contest {i}", gold_text), negatives)


def dataset(n: int = 120) -> list[conv.Raw]:
    return [raw(i) for i in range(n)]


@pytest.fixture(scope="module")
def converted() -> conv.Converted:
    return conv.convert(dataset(), 4, 7)


def questions_of(done: conv.Converted) -> list[Question]:
    return parse(json.dumps(done.questions))


def feed_bytes(question: Question) -> str:
    return "".join(feed.mode1(question).files.values())


def test_the_feed_bytes_carry_no_flag_id_depth_or_gold_word(converted: conv.Converted) -> None:
    for q in questions_of(converted)[::7]:
        text = feed_bytes(q)
        for word in ("has_answer", "gold", "depth", "bundle", "lc-b", q.id, "counterfactual", "litm", "lost in the middle"):
            assert word not in text.lower(), word
        assert text.count("Noted.") == len([t for s in q.sessions for t in s.turns if t.role == "assistant"])


def test_the_gold_turn_is_flagged_once_and_holds_the_replacement(converted: conv.Converted) -> None:
    side = {row["question_id"]: row for row in converted.side}
    for q in questions_of(converted):
        flagged = [t for s in q.sessions for t in s.turns if t.has_answer]
        assert len(flagged) == 1 and str(side[q.id]["replacement"]) in flagged[0].content and q.gold == {s.id for s in q.sessions if any(t.has_answer for t in s.turns)}
        assert q.answer == side[q.id]["replacement"] and q.text.endswith("? Answer in a few words.")


def test_each_bundle_covers_all_ten_depth_positions(converted: conv.Converted) -> None:
    by_bundle: dict[str, list[dict[str, object]]] = {}
    for row in converted.side:
        by_bundle.setdefault(str(row["bundle"]), []).append(row)
    assert len(by_bundle) == 4
    for rows in by_bundle.values():
        assert sorted(int(str(r["depth_slot"])) for r in rows) == list(range(10))
        for r in rows:  # the gold sits inside its slot's tenth of the passage list
            total, at, slot = int(str(r["passages_in_bundle"])), int(str(r["gold_position"])), int(str(r["depth_slot"]))
            assert slot * total // 10 <= at <= (slot + 1) * total // 10 - 1
    assert conv.slot_order(0) != conv.slot_order(1)  # a Latin square: the rows differ, every row is a permutation
    assert all(sorted(conv.slot_order(b)) == list(range(10)) for b in range(10))
    assert {conv.slot_order(b)[0] for b in range(10)} == set(range(10))


def test_the_replacement_differs_and_appears_nowhere_else_in_the_bundle(converted: conv.Converted) -> None:
    qs = {q.id: q for q in questions_of(converted)}
    for row in converted.side:
        original, replacement = str(row["original_answer"]), str(row["replacement"])
        assert original.casefold() != replacement.casefold()
        q = qs[str(row["question_id"])]
        turns = [t.content for s in q.sessions for t in s.turns if t.role == "user"]
        assert not any(conv.occurs(original, t) for t in turns)  # the original is gone from the whole feed (replaced in the gold, dropped elsewhere)
        assert sum(conv.occurs(replacement, t) for t in turns) == 1  # and the replacement is in exactly one passage: the gold


def test_every_question_of_a_bundle_shares_one_feed_with_identical_bytes(converted: conv.Converted) -> None:
    qs = questions_of(converted)
    assert {q.feed_id for q in qs} == {"lc-b01", "lc-b02", "lc-b03", "lc-b04"} and len(qs) == 40
    first = [q for q in qs if q.feed_id == "lc-b01"]
    assert len({feed_bytes(q) for q in first}) == 1 and len({feed.mode1(q).question_chat for q in first}) == 1
    assert feed.mode1(first[0]).question_chat == feed.neutral_tag("lc-b01", "memory") and len({feed.mode1(q).question_chat for q in qs}) == 4


def test_a_question_whose_answer_is_not_in_its_gold_passage_is_skipped_and_counted() -> None:
    order = list(range(120))
    conv.random.Random("7:select").shuffle(order)
    first, second = order[0], order[1]  # the two the converter looks at first
    data = dataset()
    data[first] = raw(first, in_gold=False)
    data[second] = conv.Raw(second, f"who won contest number {second}", ("Nobody Atall",), data[second].gold, data[second].negatives)
    done = conv.convert(data, 1, 7)
    assert done.skipped == {"answer not verbatim in the gold passage": 2}
    assert {int(str(r["nq_index"])) for r in done.side}.isdisjoint({first, second}) and len(done.questions) == 10 and done.examined == 12


def test_the_converter_refuses_a_folder_inside_a_git_checkout(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    with pytest.raises(SystemExit, match="inside a git checkout"):
        conv.main(["--data", str(tmp_path), "--out", str(tmp_path / "out")])


def test_the_question_file_reads_with_the_longmemeval_loader_and_feed_id_is_optional() -> None:
    plain = parse(json.dumps([{"question_id": "a", "question_type": "t", "question": "q", "question_date": "2024/01/01 (Mon) 09:00", "answer": "x", "haystack_session_ids": ["s"],
                               "haystack_dates": ["2024/01/01 (Mon) 09:00"], "haystack_sessions": [[]], "answer_session_ids": ["s"]}]))[0]
    assert plain.feed_id is None and plain.feed_key == "a"
    assert feed.mode1(plain).question_chat == feed.neutral_tag("a", "memory")  # no feed_id: exactly the old name


def test_the_oracle_feed_is_never_shared_and_the_floor_feed_is(converted: conv.Converted) -> None:
    qs = [q for q in questions_of(converted) if q.feed_id == "lc-b01"]
    assert len({arms.feed_for(q, 1, 65536, "oracle").question_chat for q in qs}) == 10
    assert len({arms.feed_for(q, 1, 65536, "floor").question_chat for q in qs}) == 1


def test_the_work_folder_words_of_the_benchmark_are_refused() -> None:
    for word in ("litm", "lost", "middle", "bundle", "counterfactual", "gold", "distractor"):
        assert paths.revealing_words(Path(f"/x/a-{word}-b")) == [word]


@pytest.fixture
def small(tmp_path: Path, converted: conv.Converted) -> Path:
    """One bundle (10 questions, one feed) as a questions file for the fake margin-cli."""
    path = tmp_path / "questions.json"
    path.write_text(json.dumps([q for q in converted.questions if q["feed_id"] == "lc-b01"]), encoding="utf-8")
    return path


def test_a_shared_feed_is_fed_once_and_asked_ten_times(tmp_path: Path, small: Path) -> None:
    assert drive(tmp_path, small, "--mode", "1", "--window", "4096", "--arm", "margin") == 0
    assert commands(tmp_path, "ingest") == 1 and commands(tmp_path, "ask") == 10 and commands(tmp_path, "snapshot") == 10
    assert len(list((tmp_path / "work" / "stores").glob("*.fed.json"))) == 1
    assert len(list((tmp_path / "work" / "results").rglob("*.json"))) == 10


def test_a_failed_shared_feed_drops_all_ten_questions(tmp_path: Path, small: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    flag = tmp_path / "fail-ingest"
    flag.write_text(str(phases.ATTEMPTS), encoding="utf-8")
    monkeypatch.setenv("FAKE_CLI_FAIL_INGEST", str(flag))
    assert drive(tmp_path, small, "--mode", "1", "--window", "4096", "--arm", "margin") == 0
    work = tmp_path / "work"
    ids = [q["question_id"] for q in json.loads(small.read_text(encoding="utf-8"))]
    store = ResultStore(work)
    assert commands(tmp_path, "ask") == 0 and not (work / "results").exists()
    assert all(store.dropped(Key(str(i), 1, 4096, "margin", False)) for i in ids)


def test_a_resume_after_a_failed_feed_does_not_ask_the_dropped_questions(tmp_path: Path, small: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    flag = tmp_path / "fail-ingest"
    flag.write_text(str(phases.ATTEMPTS), encoding="utf-8")
    monkeypatch.setenv("FAKE_CLI_FAIL_INGEST", str(flag))
    assert drive(tmp_path, small, "--mode", "1", "--window", "4096") == 0
    assert drive(tmp_path, small, "--mode", "1", "--window", "4096") == 0  # the failed records of all ten keep them out
    assert commands(tmp_path, "ask") == 0
    assert drive(tmp_path, small, "--mode", "1", "--window", "4096", "--retry-failed") == 0 and commands(tmp_path, "ask") == 10


@pytest.mark.parametrize(
    ("response", "right", "correct"),
    [
        ("Wilhelm Conrad Roentgen", "Wilhelm Conrad Roentgen", True),  # exact
        ("The prize went to Alice Brandt, I believe.", "Alice Brandt", True),  # substring
        ("the Alice  Brandt!", "alice brandt", True),  # articles, punctuation, case
        ("<think>maybe Bob Smith? no, Alice Brandt</think>Bob Smith", "Alice Brandt", False),  # the thinking is cut out first
        ("<think>so it is Alice Brandt</think>Alice Brandt", "Alice Brandt", True),
        ("Bob Smith", "Alice Brandt", False),  # wrong
        ("<think>never closed Alice Brandt", "Alice Brandt", False),  # cut off inside the thinking: no answer
        ("", "Alice Brandt", False),
    ],
)
def test_the_scorer_cases(response: str, right: str, correct: bool) -> None:
    assert score.best_subspan_em(response, right) is correct


def test_the_scorer_flags_refusals_and_long_answers() -> None:
    assert score.flags_of("I don't know who it was.") == ["refusal"]
    assert score.flags_of("The documents do not say, there is no answer.") == ["refusal"]
    assert score.flags_of("word " * 41) == ["over 40 words"]
    assert score.flags_of("Alice Brandt") == [] and score.flags_of("<think>x</think>") == ["empty after cutting the thinking"]


def test_the_scorer_writes_verdicts_the_analysis_reads(tmp_path: Path, converted: conv.Converted) -> None:
    from margin_bench.e2e.analysis import outcomes

    qs = [q for q in questions_of(converted) if q.feed_id == "lc-b01"][:2]
    work = tmp_path / "work"
    store = ResultStore(work)
    from .test_run import fake_result

    for q, said in zip(qs, [qs[0].answer.upper() + ".", "no idea"]):
        store.write(Key(q.id, 1, 65536, "margin", False), fake_result(Key(q.id, 1, 65536, "margin", False), said))
    written, flagged = score.score_work(work, {q.id: q for q in qs})
    assert written == 2 and flagged == Counter()
    again, _ = score.score_work(work, {q.id: q for q in qs})
    assert again == 0  # a resume asks nothing twice
    got = outcomes.load(work)
    assert {o.qid: o.correct for o in got.get(("margin", 1, 65536)).values()} == {qs[0].id: True, qs[1].id: False}
