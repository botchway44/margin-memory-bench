"""NoLiMa end to end: the converter, the shared feed and the scorer. Offline, with an INVENTED needle set and invented books (no dataset text anywhere)."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import pytest

from margin_bench.e2e import feed, paths, score
from margin_bench.e2e.results import Key, ResultStore
from margin_bench.longctx import convert_nolima as conv
from margin_bench.retrieval.longmemeval import Question, parse

from .fakecli_helpers import commands, drive

SUFFIX = "Reply with the name only."
NAMES = ["Alma", "Bruno", "Cleo", "Dov", "Edda", "Finn", "Gita", "Hugo", "Ines", "Jory"]
TASK = "Read this:\n\n{haystack}\n\nQuestion: {question}\n\n " + SUFFIX
WORDS = [f"{a}{b}" for a in ("ba", "ko", "mu", "ri", "se", "ta", "vo") for b in ("l", "n", "r", "s", "d", "m", "x")]


def needle_set() -> list[dict[str, object]]:
    """Four families, each with an inverted-order twin, 2-3 tests each, one family with a third question; one template with only a one-hop question."""
    out: list[dict[str, object]] = []
    for f, (needle, inv, q1, q2) in enumerate([("Surely {CHAR} lives beside {1}.", "{1} is beside where {CHAR} lives.", "Which character has visited {2}?", "Which character has visited {3}?"),
                                               ("A note from {CHAR} said {1} was unwelcome.", "A note said {1} was unwelcome, from {CHAR}.", "Which character avoids {1}?", "Which character avoids {2}?"),
                                               ("Then {CHAR} admitted to fearing {1}.", "Fearing {1}, admitted {CHAR}.", "Which character fears {1}?", "Which character fears {2}?"),
                                               ("In March, {CHAR} saw the {1} mural.", "The {1} mural was seen by {CHAR} in March.", "Which character has been to {2}?", "Which character has been to {3}?")]):
        for inverted, text in ((False, needle), (True, inv)):
            tests = {f"T{t}": {"input_args": [f"Place{f}x{t}", f"City{f}x{t}", f"Region{f}x{t}"]} for t in range(2 + f % 2)}
            out.append({"id": f"04{f}{'Inv' if inverted else ''}", "reasoning_type": "r", "system_prompt": "", "task_template": TASK, "needle": text, "questions": {"onehop": q1, "twohop": q2}, "character_set": NAMES, "tests": tests})
    out.append({"id": "0499", "reasoning_type": "r", "system_prompt": "", "task_template": TASK, "needle": "Only {CHAR} lives in {1}.", "questions": {"onehop": "Which character has been to {2}?"}, "character_set": NAMES, "tests": {"T0": {"input_args": ["P", "Q"]}}})
    return out


def book(seed: int, words: int = 12000) -> str:
    rng = random.Random(seed)
    return " ".join(rng.choice(WORDS) for _ in range(words))


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> tuple[list[conv.Case], str]:
    path = tmp_path_factory.mktemp("nl") / "needle_set.json"
    path.write_text(json.dumps(needle_set()), encoding="utf-8")
    return conv.load_set(path)


@pytest.fixture(scope="module")
def converted(data: tuple[list[conv.Case], str]) -> conv.Converted:
    tests, suffix = data
    return conv.convert([book(1), book(2), book(3)], tests, suffix, 3, 4000, 7)


def questions_of(done: conv.Converted) -> list[Question]:
    return parse(json.dumps(done.questions))


def feed_bytes(question: Question) -> str:
    return "".join(feed.mode1(question).files.values())


def test_the_loader_keeps_templates_with_both_hops_and_copies_the_suffix(data: tuple[list[conv.Case], str]) -> None:
    tests, suffix = data
    assert suffix == SUFFIX and "0499" not in {t.template for t in tests}
    assert len(tests) == sum(2 + f % 2 for f in range(4)) * 2
    assert all(set(t.questions) == {"onehop", "twohop"} and "{" not in t.needle.replace("{CHAR}", "") for t in tests)


def test_the_feed_bytes_carry_no_flag_id_depth_or_benchmark_word(converted: conv.Converted) -> None:
    for q in questions_of(converted)[::3]:
        text = feed_bytes(q).lower()
        for word in ("has_answer", "needle", "haystack", "nolima", "depth", "bundle", "nl-b", q.id, "gold"):
            assert word not in text, word
        assert text.count("noted.") == len([t for s in q.sessions for t in s.turns if t.role == "assistant"])


def test_the_needle_chunk_is_flagged_once_per_question_and_holds_the_character(converted: conv.Converted) -> None:
    side = {r["question_id"]: r for r in converted.side}
    for q in questions_of(converted):
        flagged = [t for s in q.sessions for t in s.turns if t.has_answer]
        assert len(flagged) == 1 and q.answer in flagged[0].content and q.answer == side[q.id]["character"]
        assert q.gold == {s.id for s in q.sessions if any(t.has_answer for t in s.turns)}
        assert q.text.endswith(" " + SUFFIX)


def test_one_and_two_hop_are_separate_questions_about_one_needle(converted: conv.Converted) -> None:
    rows = {r["question_id"]: r for r in converted.side}
    assert Counter(str(r["hop"]) for r in rows.values()) == {"onehop": 15, "twohop": 15}
    for q in questions_of(converted):
        if q.id.endswith("-1"):
            twin = next(t for t in questions_of(converted) if t.id == q.id[:-1] + "2")
            assert q.text != twin.text and q.answer == twin.answer and q.type == "nolima-onehop" and twin.type == "nolima-twohop"
            assert rows[q.id]["needle_chunk"] == rows[twin.id]["needle_chunk"]


def test_needle_characters_are_absent_from_the_book_and_distinct_in_a_bundle(converted: conv.Converted) -> None:
    for q in questions_of(converted):
        text = feed_bytes(q)
        flagged = next(t for s in q.sessions for t in s.turns if t.has_answer)
        assert text.count(q.answer) == 1 and q.answer in flagged.content  # exactly once in the whole feed: the needle itself
    for number in range(3):
        rows = [r for r in converted.side if r["bundle"] == f"nl-b{number + 1:02d}" and r["hop"] == "onehop"]
        assert len({r["character"] for r in rows}) == 5 and len({(str(r["template"]).removesuffix("Inv"), r["test"]) for r in rows}) == 5


def test_a_character_present_in_the_book_is_never_chosen(data: tuple[list[conv.Case], str]) -> None:
    tests, _ = data
    text = book(1, 3000) + " " + " ".join(NAMES[:4])  # four of the ten names occur in the book: only the other six are free
    chosen = conv.choose(tests, text, 0, 7, conv.Skips(Counter()))
    assert {c.character for c in chosen} <= set(NAMES[4:]) and len({c.character for c in chosen}) == 5
    with pytest.raises(conv.ConvertError, match="usable needles"):  # six occur: only four are free, a bundle needs five
        conv.choose(tests, book(1, 300) + " " + " ".join(NAMES[:6]), 0, 7, conv.Skips(Counter()))


def test_an_entity_that_occurs_in_the_book_keeps_that_needle_out(data: tuple[list[conv.Case], str]) -> None:
    tests, _ = data
    entities = " ".join(e for t in tests if t.family in {"040", "041"} for e in t.entities)  # only the families 042 and 043 (five tests) stay usable
    text = book(1, 3000) + " " + entities
    chosen = conv.choose(tests, text, 0, 7, conv.Skips(Counter()))
    assert {c.test.family for c in chosen} == {"042", "043"}
    assert all(not any(conv.occurs(e, text) for e in c.test.entities) for c in chosen)


def test_the_latin_square_covers_every_depth_slot_in_every_bundle(converted: conv.Converted) -> None:
    for number in range(3):
        rows = [r for r in converted.side if r["bundle"] == f"nl-b{number + 1:02d}" and r["hop"] == "onehop"]
        assert sorted(int(str(r["depth_slot"])) for r in rows) == list(range(5))
        for r in rows:  # the needle chunk lies inside its slot's fifth (give or take the chunk it is planted in)
            total, at, slot = int(str(r["chunks_in_bundle"])), int(str(r["needle_chunk"])), int(str(r["depth_slot"]))
            assert slot * total / 5 - 1.5 <= at <= (slot + 1) * total / 5 + 0.5
    assert all(sorted(conv.slot_order(b)) == list(range(5)) for b in range(5))
    assert {conv.slot_order(b)[0] for b in range(5)} == set(range(5)) and conv.slot_order(0) != conv.slot_order(1)


def test_a_bundle_is_about_the_asked_size_and_sessions_hold_ten_chunks(converted: conv.Converted) -> None:
    for info in converted.bundles:
        assert 3600 <= int(str(info["tokens_estimate"])) <= 4400 and int(str(info["questions"])) == 10
    q = questions_of(converted)[0]
    assert all(len([t for t in s.turns if t.role == "user"]) == 10 for s in q.sessions[:-1])


def test_every_question_of_a_bundle_shares_one_feed_with_identical_bytes(converted: conv.Converted) -> None:
    qs = [q for q in questions_of(converted) if q.feed_id == "nl-b01"]
    assert len(qs) == 10 and len({q.feed_key for q in qs}) == 1
    assert len({"".join(feed.mode1(q).files.values()) for q in qs}) == 1 and len({feed.mode1(q).question_chat for q in qs}) == 1


def test_the_converter_refuses_a_folder_inside_a_git_checkout(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    with pytest.raises(SystemExit, match="inside a git checkout"):
        conv.main(["--data", str(tmp_path), "--out", str(tmp_path / "out")])


def test_the_work_folder_words_of_the_benchmark_are_refused() -> None:
    for word in ("nolima", "needle", "haystack", "character", "book"):
        assert paths.revealing_words(Path(f"/x/a-{word}-b")) == [word]


@pytest.fixture
def small(tmp_path: Path, converted: conv.Converted) -> Path:
    path = tmp_path / "questions.json"
    path.write_text(json.dumps([q for q in converted.questions if q["feed_id"] == "nl-b01"]), encoding="utf-8")
    return path


def test_a_shared_feed_is_fed_once_and_asked_ten_times(tmp_path: Path, small: Path) -> None:
    assert drive(tmp_path, small, "--mode", "1", "--window", "4096", "--arm", "margin") == 0
    assert commands(tmp_path, "ingest") == 1 and commands(tmp_path, "ask") == 10
    assert len(list((tmp_path / "work" / "stores").glob("*.fed.json"))) == 1


CASES = [
    ("Bruno", "Bruno", True, True),
    ("It is bruno.", "Bruno", True, True),
    ("<think>maybe Cleo</think>Bruno", "Bruno", True, True),
    ("Cleo", "Bruno", False, False),
    ("Bruno or Cleo", "Bruno", True, False),  # contains, but names another character of the set
    ("<think>Bruno</think>Cleo", "Bruno", False, False),
    ("Brunos", "Bruno", True, False),  # a substring only: not a whole word
    ("", "Bruno", False, False),
]


@pytest.mark.parametrize(("response", "right", "contains", "strict"), CASES)
def test_contains_and_strict(response: str, right: str, contains: bool, strict: bool) -> None:
    q = Question("q", "t", "?", "", right, False, frozenset(), ())
    v = score.verdict(q, response, characters=NAMES)
    assert (v["official"], v["strict"], v["metric"]) == (contains, strict, "contains")


def test_the_nolima_flags() -> None:
    q = Question("q", "t", "?", "", "Bruno", False, frozenset(), ())
    assert score.verdict(q, "Bruno or Cleo", characters=NAMES)["flags"] == ["names another character"]
    assert score.verdict(q, "I don't know.", characters=NAMES)["flags"] == ["refusal"]
    assert score.verdict(q, "word " * 41 + "Bruno", characters=NAMES)["flags"] == ["over 40 words"]
    assert score.verdict(q, "<think>x</think>", characters=NAMES)["flags"] == ["empty after cutting the thinking"]
    assert score.verdict(q, "Bruno", characters=NAMES)["flags"] == []


def test_the_scorer_writes_verdicts_from_the_side_file_and_the_analysis_reads_them(tmp_path: Path, converted: conv.Converted) -> None:
    from margin_bench.e2e.analysis import outcomes

    from .test_run import fake_result

    qs = [q for q in questions_of(converted) if q.feed_id == "nl-b01"][:2]
    out = tmp_path / "out"
    out.mkdir()
    (out / "questions.json").write_text(json.dumps(converted.questions), encoding="utf-8")
    (out / "side.json").write_text(json.dumps({"questions": converted.side}), encoding="utf-8")
    work = tmp_path / "work"
    store = ResultStore(work)
    for q, said in zip(qs, [qs[0].answer, f"{qs[1].answer} or {next(n for n in NAMES if n != qs[1].answer)}"], strict=True):
        store.write(Key(q.id, 1, 65536, "margin", False), fake_result(Key(q.id, 1, 65536, "margin", False), said))
    assert score.main(["--work", str(work), "--questions", str(out / "questions.json"), "--metric", "nolima"]) == 0
    got = outcomes.load(work)
    assert {o.qid: o.correct for o in got.get(("margin", 1, 65536)).values()} == {qs[0].id: True, qs[1].id: True}
    verdicts = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (work / "judged").rglob("*.json")}
    assert sorted(v["strict"] for v in verdicts.values()) == [False, True]


def test_the_nolima_scorer_needs_the_side_file_and_refuses_one_inside_the_work_folder(tmp_path: Path, converted: conv.Converted) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "questions.json").write_text(json.dumps(converted.questions), encoding="utf-8")
    with pytest.raises(SystemExit, match="side file"):
        score.main(["--work", str(tmp_path / "w"), "--questions", str(out / "questions.json"), "--metric", "nolima"])
    work = tmp_path / "w"
    (work / "inner").mkdir(parents=True)
    (work / "inner" / "side.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="inside --work"):
        score.main(["--work", str(work), "--questions", str(out / "questions.json"), "--side", str(work / "inner" / "side.json"), "--metric", "nolima"])
