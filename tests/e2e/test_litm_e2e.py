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


def code(i: int) -> str:
    """Two letters that differ for every i below 676: names built from them never share a word."""
    return chr(97 + i % 26) + chr(97 + i // 26 % 26)


def person(i: int) -> str:
    return f"Fa{code(i)}o Zu{code(i)[::-1]}na"


def raw(i: int, answer: str | None = None, in_gold: bool = True) -> conv.Raw:
    name = answer if answer is not None else person(i)
    gold_text = f"Report {i}. The winner of contest number {i} was {name}, who then retired to a quiet farm. Contest {i} was held in a hall." if in_gold else f"Report {i}. Nobody won contest {i}."
    negatives = tuple((f"Topic {i} {k}", f"Passage {k} about topic {i}: weather and farms. " + ("The winner was someone else. " if k == 3 else "") + f"Serial {i}-{k}.") for k in range(19))
    return conv.Raw(i, f"who won contest number {i}", (name,), (f"Contest {i}", gold_text), negatives)


def dataset(n: int = 120) -> list[conv.Raw]:
    return [raw(i) for i in range(n)]


@pytest.fixture(scope="module")
def converted() -> conv.Converted:
    return conv.convert(mixed(), 4, 7)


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
    done = conv.convert(data, 1, 7, conv.Rules({"who": 10}))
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
    assert written == 2 and flagged == Counter({"refusal": 1})
    again, _ = score.score_work(work, {q.id: q for q in qs})
    assert again == 0  # a resume asks nothing twice
    got = outcomes.load(work)
    assert {o.qid: o.correct for o in got.get(("margin", 1, 65536)).values()} == {qs[0].id: True, qs[1].id: False}


def test_the_scorer_flags_the_original_answer_and_reports_the_strict_variant(tmp_path: Path, converted: conv.Converted) -> None:
    from .test_run import fake_result

    q = questions_of(converted)[0]
    original = str(converted.side[0]["original_answer"])
    store = ResultStore(tmp_path / "work")
    key = Key(q.id, 1, 65536, "margin", False)
    store.write(key, fake_result(key, f"It was {original}, I think."))
    _, flagged = score.score_work(tmp_path / "work", {q.id: q}, {q.id: original})
    assert flagged == Counter({"said_original": 1})
    verdict = json.loads((tmp_path / "work" / "judged" / key.relative().relative_to("results")).read_text(encoding="utf-8"))
    assert verdict["official"] is False and "said_original" in verdict["flags"]
    loose = score.verdict(q, q.answer + "7")  # the right answer inside a longer word: counts for the paper's metric, not for the strict one
    assert loose["official"] is True and loose["strict"] is False
    assert score.best_subspan_em("in 19861", "1986") and not score.whole_word_em("in 19861", "1986")  # the paper's metric is a substring; the strict one is whole words
    assert score.whole_word_em("It was 1986.", "1986")
    assert score.flags_of("no idea") == ["refusal"] and score.flags_of("unknown") == ["refusal"] and score.flags_of("It cannot be determined") == ["refusal"]


def test_the_scorer_needs_the_questions_outside_the_work_folder(tmp_path: Path) -> None:
    (tmp_path / "work").mkdir()
    inside = tmp_path / "work" / "questions.json"
    inside.write_text("[]", encoding="utf-8")
    with pytest.raises(SystemExit, match="inside --work"):
        score.main(["--work", str(tmp_path / "work"), "--questions", str(inside)])
    with pytest.raises(SystemExit):
        score.main(["--work", str(tmp_path / "work")])  # --questions is required


def test_the_source_of_a_converted_file_is_not_labelled_longmemeval(tmp_path: Path, converted: conv.Converted) -> None:
    from margin_bench.e2e import provenance

    folder = tmp_path / "d"
    folder.mkdir()
    (folder / "questions.json").write_text("[]", encoding="utf-8")
    assert provenance.dataset_source(folder / "questions.json") == provenance.LME_SOURCE
    (folder / "side.json").write_text(json.dumps({"settings": {"variant": "counterfactual"}}), encoding="utf-8")
    assert "lost-in-the-middle" in provenance.dataset_source(folder / "questions.json") and "LongMemEval" not in provenance.dataset_source(folder / "questions.json")


def test_questions_are_typed_by_their_first_interrogative_and_answers_must_fit_the_type() -> None:
    kinds = {"who wrote it": "who", "in what year did it end": "year", "when did it end": "year", "how many legs": "count", "where is it": "where", "what is it": None, "how do i": None,
             "which team won": None, "whose car is it": None, "the man who knew when": "who"}
    assert {q: conv.question_kind(q) for q in kinds} == kinds
    assert conv.fits("year", "1986") and not conv.fits("year", "19860") and not conv.fits("year", "Paris")
    assert conv.fits("count", "660") and not conv.fits("count", "660 quadrillion US gallons")
    assert conv.fits("who", "Alice Adler") and conv.fits("who", "Mary Jane Watson") and not conv.fits("who", "Alice") and not conv.fits("who", "Book of Job") and not conv.fits("who", "Alice B. Toklas")
    assert conv.fits("where", "Toledo") and conv.fits("where", "New York") and not conv.fits("where", "inside the cell nucleus") and not conv.fits("where", "Los Angeles County Jail")


def mixed(n: int = 300) -> list[conv.Raw]:
    """Questions of every type, so a replacement has to come from the right bucket."""
    out: list[conv.Raw] = []
    for i in range(n):
        kind = i % 5
        if kind == 0:
            out.append(raw(i))  # who
        elif kind == 1:
            year = str(1900 + i)
            out.append(conv.Raw(i, f"when was event {i} held", (year,), (f"Event {i}", f"Event {i} was held in {year} at the hall."), raw(i).negatives))
        elif kind == 2:
            count = str(100 + i * 3)
            out.append(conv.Raw(i, f"how many seats did hall {i} have", (count,), (f"Hall {i}", f"Hall {i} had {count} seats in total."), raw(i).negatives))
        elif kind == 3:
            place = f"Plac{code(i)}ia"
            out.append(conv.Raw(i, f"where is hall {i}", (place,), (f"Hall {i}", f"Hall {i} stands in {place} near the river."), raw(i).negatives))
        else:
            out.append(conv.Raw(i, f"what is hall {i} made of", ("Stone",), (f"Hall {i}", f"Hall {i} is made of Stone."), raw(i).negatives))
    return out


def test_a_replacement_has_the_type_of_the_question_and_other_types_are_skipped() -> None:
    done = conv.convert(mixed(), 2, 7, conv.Rules({"who": 3, "year": 3, "where": 2, "count": 2}))
    assert len(done.questions) == 20
    assert set(Counter(str(r["kind"]) for r in done.side)) == {"who", "year", "count", "where"}
    for row in done.side:
        kind, orig, new = str(row["kind"]), str(row["original_answer"]), str(row["replacement"])
        assert conv.fits(kind, new) and (kind == "year" or abs(conv.size(kind, orig) - conv.size(kind, new)) <= 1)
    assert done.skipped.get("question type not covered (only who / when / where; how-many is not represented)", 0) > 0


def test_a_bundle_holds_at_most_its_quota_of_each_type_and_the_report_counts_them() -> None:
    done = conv.convert(mixed(), 3, 7)
    assert all(info["kinds"] == {"who": 4, "year": 4, "where": 2} for info in done.bundles) and done.report()["kinds"] == {"who": 12, "year": 12, "where": 6}
    assert done.skipped.get("the bundle already holds its quota of this question type", 0) > 0
    assert Counter(str(r["kind"]) for r in done.side if r["bundle"] == "lc-b01") == Counter({"who": 4, "year": 4, "where": 2})


def raw_with(text: str, answers: tuple[str, ...], question: str = "who won contest number 1", title: str = "Contest 1") -> conv.Raw:
    return conv.Raw(1, question, answers, (title, text), raw(1).negatives)


@pytest.mark.parametrize(
    ("text", "answers", "title", "left"),
    [
        ("Alice Adler won. Later Adler retired.", ("Alice Adler",), "Contest 1", "word 'Adler'"),  # a word of the original survives
        ("Alice Adler won; also known as the Champ.", ("Alice Adler", "the Champ"), "Contest 1", "alias 'the Champ'"),  # another accepted answer survives
        ("In 1990 and through the 1990s it grew.", ("1990",), "Contest 1", "the original as a substring"),  # catches 1990s
        ("Alice Adler won.", ("Alice Adler",), "Prize of Adler Hall", "word 'Adler'"),  # in the title
        ("Lee Rom won. Later Rom retired.", ("Lee Rom",), "Contest 1", "word 'Rom'"),  # a three-letter surname survives
        ("Alice Adler won.", ("Alice Adler",), "Contest 1", None),  # clean
    ],
)
def test_nothing_of_the_original_may_survive_in_the_gold_passage(text: str, answers: tuple[str, ...], title: str, left: str | None) -> None:
    found = conv.survivors(raw_with(text, answers, title=title), answers[0], "Zed Zorro" if answers[0] != "1990" else "1850")
    assert (left is None and found == []) or (left is not None and left in found)
    skips = conv.Skips(Counter())
    pool = {"who": ["Zed Zorro", "Mia Moon"], "year": ["1850", "1700"], "count": [], "where": []}
    picked = conv.try_pick(raw_with(text, answers, title=title, question="when was it" if answers[0] == "1990" else "who won contest number 1"), [], pool, 7, skips)
    assert (picked is None) == (left is not None)
    assert (skips.counts == Counter({"part of the original survives in the gold passage": 1})) == (left is not None)


def picked(text: str, original: str, replacement: str, question: str, title: str = "Other") -> conv.Picked:
    return conv.Picked(conv.Raw(9, question, (original,), (title, text), raw(9).negatives), original, replacement, "r", "who")


def test_a_replacement_never_lands_in_another_replaced_gold_a_question_or_a_title() -> None:
    pool = {"who": ["Zed Zorro", "Mia Moon"], "year": [], "count": [], "where": []}
    mine = raw_with("Alice Adler won.", ("Alice Adler",))
    pick = lambda taken: conv.choose_replacement(mine, "Alice Adler", "who", pool, taken, 7)
    assert pick([]) is not None
    for taken in (
        picked("Bob Ray won and later Zed Zorro and Mia Moon sang.", "Bob Ray", "Cy Dunn", "who won it"),  # the candidate sits in another bundle gold: the text
        picked("Bob Ray won.", "Bob Ray", "Cy Dunn", "who is Zed Zorro and who is Mia Moon"),  # in another question
        picked("Bob Ray won.", "Bob Ray", "Cy Dunn", "who won it", title="Zed Zorro and Mia Moon"),  # in another gold's title
        picked("Bob Ray won.", "Bob Ray", "Zed Zorro and Mia Moon", "who won it"),  # in another replacement; that replacement is also written into the passage
    ):
        assert pick([taken]) is None
    after_replacement = picked("Bob Ray won.", "Bob Ray", "Zed Zorro", "who won it")  # the replaced text holds Zed Zorro, not the original: only the replaced text counts
    chosen = pick([after_replacement])
    assert chosen is not None and chosen[0] == "Mia Moon"


def test_a_later_question_whose_gold_holds_an_earlier_answer_in_its_title_is_skipped() -> None:
    skips = conv.Skips(Counter())
    taken = [picked("Bob Ray won.", "Bob Ray", "Cy Dunn", "who won it")]
    pool = {"who": ["Zed Zorro"], "year": [], "count": [], "where": []}
    assert conv.try_pick(raw_with("Alice Adler won.", ("Alice Adler",), title="Cy Dunn Hall"), taken, pool, 7, skips) is None
    assert skips.counts == Counter({"answer conflicts with another gold passage or question of the bundle": 1})


def test_a_surname_alone_in_the_questions_own_negatives_skips_the_question() -> None:
    clean_raw = raw_with("Alice Adler won.", ("Alice Adler",))
    leaky = conv.Raw(1, clean_raw.question, clean_raw.answers, clean_raw.gold, (*clean_raw.negatives[:5], ("Topic", "Old Sir Adler founded the town."), *clean_raw.negatives[5:]))
    pool = {"who": ["Zed Zorro", "Mia Moon"], "year": [], "count": [], "where": []}
    skips = conv.Skips(Counter())
    assert conv.try_pick(clean_raw, [], pool, 7, conv.Skips(Counter())) is not None
    assert conv.try_pick(leaky, [], pool, 7, skips) is None
    assert skips.counts == Counter({"a distinctive word of the original is in the question's own negatives": 1})
    assert conv.distinctive("Alice Adler", "who", "who won it") == ("Alice", "Adler") and conv.distinctive("Alice Adler", "who", "did alice win") == ("Adler",)
    assert conv.distinctive("Bo Lee", "who", "who is it") == ("Lee",) and conv.distinctive("Rome", "where", "where is it") == ("Rome",)


def test_a_bundle_negative_with_the_surname_of_any_original_is_dropped() -> None:
    data = [raw(i) for i in range(10)]
    surname = person(0).split()[1]
    data[3] = conv.Raw(3, data[3].question, data[3].answers, data[3].gold, (("Other", f"Sir {surname} founded a town."), *data[3].negatives[1:]))
    skips = conv.Skips(Counter())
    pool = {"who": [person(i) for i in range(50, 60)], "year": [], "count": [], "where": []}
    picked: list[conv.Picked] = []
    for r in data:
        found = conv.try_pick(r, picked, pool, 7, skips, conv.Rules({"who": 10}))
        assert found is not None, skips.counts
        picked.append(found)
    order, _, dropped, _ = conv.layout(picked, 0, 7)
    text = "\n".join(conv.passage_text(x) for x in order)
    assert surname not in text and dropped >= 1
    for p in picked:
        assert not any(conv.occurs(w, text) for w in p.distinct)  # no distinctive word of any original is anywhere in the fed bundle


def test_a_replacement_year_stays_close_and_keeps_its_rank_among_the_other_years() -> None:
    text = "The team won five titles, in 2001, 1956, 1975, 2015 and 2017."
    row = conv.Raw(1, "what year did the team win its first title", ("1956",), ("Team", text), raw(1).negatives)
    got = conv.year_candidates(row, "1956")
    assert got and all(1941 <= int(y) <= 1971 and int(y) < 1975 and y not in ("1956",) for y in got)  # the earliest stays the earliest
    mid = conv.Raw(1, "when", ("1975",), ("Team", text), raw(1).negatives)
    assert all(1956 < int(y) < 2001 for y in conv.year_candidates(mid, "1975"))  # in the middle: between the same two years
    last = conv.Raw(1, "when", ("2017",), ("Team", text), raw(1).negatives)
    assert all(int(y) > 2015 and int(y) <= 2018 for y in conv.year_candidates(last, "2017"))  # the latest stays the latest, never after 2018
    old = conv.Raw(1, "when", ("1750",), ("Team", "It began in 1750."), raw(1).negatives)
    assert conv.year_candidates(old, "1750") == []  # nothing before 1800
    chosen = conv.choose_replacement(row, "1956", "year", {"who": [], "year": [], "count": [], "where": []}, [], 7)
    assert chosen is not None and int(chosen[0]) < 1975 and "within 15" in chosen[1]


def test_organisations_and_people_do_not_cross_into_the_wrong_pool() -> None:
    names = {"alice"}
    assert conv.has_org_word("Universal Pictures") and conv.has_org_word("Stanford Cardinal") and conv.has_org_word("MGM Resorts International") and not conv.has_org_word("Alice Adler")
    assert conv.looks_like_person("Alice Hoard", names) and not conv.looks_like_person("New York", names)
    data = [conv.Raw(i, "who made it", (a,), (f"T{i}", f"Made by {a} long ago."), raw(i).negatives) for i, a in enumerate(["Alice Adler", "Universal Pictures", "Bob Brown"])]
    pool = conv.eligible_pool(data)
    assert pool["who"] == ["Alice Adler", "Bob Brown"]
    where = [conv.Raw(i, "where is it", (a,), (f"T{i}", f"It is in {a} today."), raw(i).negatives) for i, a in enumerate(["Alice Hoard", "Toledo", "New York"])]
    assert conv.eligible_pool([*data, *where])["where"] == ["Toledo", "New York"]  # Alice Hoard looks like a person: Alice is a first name of the who answers


def test_a_who_original_next_to_a_pronoun_or_an_organisation_is_skipped() -> None:
    pool = {"who": ["Zed Zorro", "Mia Moon"], "year": [], "count": [], "where": []}
    for text, why in (("Alice Adler wrote it. She also sang.", "a gendered pronoun sits next to the answer"), ("Alice Adler won. It was in May. He left.", None)):
        skips = conv.Skips(Counter())
        got = conv.try_pick(raw_with(text, ("Alice Adler",)), [], pool, 7, skips)
        assert (got is None) == (why is not None) and (why is None or skips.counts == Counter({why: 1}))
    skips = conv.Skips(Counter())
    assert conv.try_pick(raw_with("Universal Pictures made it.", ("Universal Pictures",)), [], pool, 7, skips) is None and skips.counts == Counter({"answer is an organisation": 1})


def test_the_exclude_list_vetoes_originals_and_replacements() -> None:
    pool = {"who": ["Zed Zorro", "Mia Moon"], "year": [], "count": [], "where": []}
    skips = conv.Skips(Counter())
    assert conv.try_pick(raw_with("Alice Adler won.", ("Alice Adler",)), [], pool, 7, skips, conv.Rules(excluded=frozenset({"alice adler"}))) is None and skips.counts == Counter({"answer vetoed by the exclude list": 1})
    got = conv.try_pick(raw_with("Alice Adler won.", ("Alice Adler",)), [], pool, 7, conv.Skips(Counter()), conv.Rules(excluded=frozenset({"zed zorro"})))
    assert got is not None and got.replacement == "Mia Moon"
    assert conv.choose_replacement(raw_with("Alice Adler won.", ("Alice Adler",)), "Alice Adler", "who", {"who": ["Zed Zorro"], "year": [], "count": [], "where": []}, [], 7, conv.Rules(excluded=frozenset({"zed zorro"}))) is None


def test_the_exclude_list_is_read_and_recorded_in_side_json(tmp_path: Path) -> None:
    data = tmp_path / "data" / "qa_data" / "20_total_documents"
    data.mkdir(parents=True)
    import gzip

    with gzip.open(data / "nq-open-20_total_documents_gold_at_0.jsonl.gz", "wt", encoding="utf-8") as out:
        for r in mixed(300):
            ctxs = [{"title": r.gold[0], "text": r.gold[1], "isgold": True}, *({"title": t, "text": x, "isgold": False} for t, x in r.negatives)]
            out.write(json.dumps({"question": r.question, "answers": list(r.answers), "ctxs": ctxs}) + "\n")
    veto = tmp_path / "veto.txt"
    veto.write_text(f"{person(0)}\n", encoding="utf-8")
    assert conv.main(["--data", str(tmp_path / "data"), "--out", str(tmp_path / "out"), "--bundles", "1", "--exclude-answers", str(veto)]) == 0
    settings = json.loads((tmp_path / "out" / "side.json").read_text(encoding="utf-8"))["settings"]
    assert settings["excluded_answers"] == [person(0).casefold()] and settings["exclude_answers_file"] == "veto.txt" and settings["quota"] == {"who": 4, "year": 4, "where": 2}
    with pytest.raises(SystemExit, match="add up to 10"):
        conv.main(["--data", str(tmp_path / "data"), "--out", str(tmp_path / "out2"), "--quota", "who=5,year=4"])


def test_a_new_replacement_is_never_the_original_of_another_question_in_the_bundle() -> None:
    pool = {"who": ["Bob Ray", "Mia Moon"], "year": [], "count": [], "where": []}
    taken = [picked("Bob Ray won.", "Bob Ray", "Cy Dunn", "who won it")]
    mine = raw_with("Alice Adler won.", ("Alice Adler",), title="T")
    got = conv.choose_replacement(mine, "Alice Adler", "who", pool, taken, 7)
    assert got is not None and got[0] == "Mia Moon"


def test_said_original_uses_whole_words_and_a_missing_side_file_warns(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert score.flags_of("It was in the 1990s.", "1990") == [] and score.flags_of("It was 1990.", "1990") == ["said_original"]
    qpath = tmp_path / "q" / "questions.json"
    qpath.parent.mkdir()
    qpath.write_text("[]", encoding="utf-8")
    assert score.main(["--work", str(tmp_path / "work"), "--questions", str(qpath)]) == 0
    assert "said_original flag can never be raised" in capsys.readouterr().err


def test_strict_accepts_a_possessive_and_the_papers_metric_is_unchanged() -> None:
    assert score.whole_word_em("It was Ernest Rutherford's discovery.", "Ernest Rutherford") and score.whole_word_em("It was Ernest Rutherford\u2019s.", "Ernest Rutherford")
    assert not score.whole_word_em("Rutherfordian", "Rutherford")
    assert score.normalise("Rutherford's") == "rutherfords"  # official: exactly the paper's normalisation (punctuation removed), a substring match
    assert score.best_subspan_em("Rutherford's", "Rutherford") and score.best_subspan_em("Rutherfordian", "Rutherford")


def test_a_refusal_phrase_must_be_whole_words() -> None:
    assert score.flags_of("Mirabi cannot drink milk") == []  # an invented name ending in "i" before "cannot"
    assert score.flags_of("Unknowns of the plot") == [] and score.flags_of("It is unknown.") == ["refusal"]
    assert score.flags_of("Well, I cannot say.") == ["refusal"]
