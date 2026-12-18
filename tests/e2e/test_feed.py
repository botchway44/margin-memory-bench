"""The feeders: a LongMemEval question becomes the files margin-cli reads, byte for byte equal to golden files written by hand (C-434, slice S1).

Goldens are in margin_bench/e2e/fixtures/golden/<fixture>/<question>/mode<M>/. Dates are UTC; each message is stamped session date + k seconds (k = place in
the session); sessions are fed oldest first and two sessions at the same time keep the dataset order; a user turn with no assistant turn after it gets an
empty assistant line half a second later (ingest reads pairs). No date text is ever added to a message.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from margin_bench.e2e import feed
from margin_bench.e2e.testing import GOLDEN, ORDER, TINY, load_questions
from margin_bench.retrieval.longmemeval import Question, Session, Turn

CASES = [("tiny", TINY, "q1"), ("tiny", TINY, "q2"), ("tiny", TINY, "q5"), ("order", ORDER, "o1")]


def golden_files(fixture: str, qid: str, mode: int) -> dict[str, str]:
    folder = GOLDEN / fixture / qid / f"mode{mode}"
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(folder.iterdir())}


@pytest.mark.parametrize("fixture,path,qid", CASES)
@pytest.mark.parametrize("mode", [1, 2])
def test_feed_files_equal_the_hand_written_goldens(fixture: str, path: Path, qid: str, mode: int, tmp_path: Path) -> None:
    built = feed.build(load_questions(path)[qid], mode)
    built.write(tmp_path)
    written = {p.name: p.read_text(encoding="utf-8") for p in sorted(tmp_path.iterdir())}
    assert written == golden_files(fixture, qid, mode)


def test_mode1_is_one_chat_and_mode2_one_chat_per_session_in_one_project() -> None:
    q = load_questions(ORDER)["o1"]
    tag = feed.neutral_tag("o1", "memory")
    one = feed.mode1(q)
    assert one.question_chat == tag and one.ingests == ((tag, "turns.jsonl"),) and one.seed_file is None and one.names == {"tag": tag, "chat": tag}
    many = feed.mode2(q)
    assert many.question_chat == f"{tag}-q" and [c for c, _ in many.ingests] == [f"{tag}-s01", f"{tag}-s02", f"{tag}-s03", f"{tag}-s04"] and many.seed_file == "seed.jsonl"
    seeds = [json.loads(line) for line in many.files["seed.jsonl"].splitlines()]
    assert {s["workspace"] for s in seeds} == {many.workspace} and many.workspace == "p-" + tag[2:] and all(s["messages"] == [] for s in seeds)
    assert many.names["workspace"] == many.workspace


@pytest.mark.parametrize("mode", [1, 2])
@pytest.mark.parametrize("arm", ["margin", "hybrid", "floor", "oracle"])
def test_no_feed_file_path_or_project_name_gives_away_the_question_or_the_arm(mode: int, arm: str) -> None:
    """The store writes the chat id into the chat's first line ("Set working directory to [file://.../<chat>/work]"); the model reads it."""
    from margin_bench.e2e import arms as armsmod

    q = load_questions(TINY)["q4_abs"]
    built = armsmod.feed_for(q, mode if arm in armsmod.MEMORY_ARMS else 1, 65536, arm)
    seen = [built.question_chat, built.workspace, *built.names.values(), *built.files, *(c for c, _ in built.ingests), *(f for _, f in built.ingests), built.files.get("seed.jsonl", "")]
    for text in seen:
        for banned in ("_abs", "abs", "floor", "oracle", "margin", "hybrid", "q4"):
            assert banned not in text.lower().replace("seed.jsonl", ""), (banned, text)


def test_order_is_by_date_and_a_tie_keeps_the_dataset_order() -> None:
    q = load_questions(ORDER)["o1"]
    assert [s.id for s in q.sessions] == ["late", "early", "tieZ", "tieB"]  # the file is NOT in date order
    assert [s.id for s in feed.in_date_order(q.sessions)] == ["early", "tieZ", "tieB", "late"]


def test_the_padded_turns_are_listed_so_the_trace_can_say_so() -> None:
    q = load_questions(ORDER)["o1"]
    assert feed.mode1(q).padded == ("tieZ turn 0", "late turn 2")


def test_no_date_text_reaches_any_message() -> None:
    for path, qid in ((TINY, "q1"), (ORDER, "o1")):
        q = load_questions(path)[qid]
        for mode in (1, 2):
            built = feed.build(q, mode)
            for name, text in built.files.items():
                if name == "seed.jsonl":
                    continue
                for line in text.splitlines():
                    assert "2024" not in json.loads(line)["content"] and "Session" not in json.loads(line)["content"]


@pytest.mark.parametrize("bad", ["2024-01-01", "2024/13/01 (Mon) 09:00", "2024/01/01 09:00", ""])
def test_a_date_that_is_not_the_longmemeval_spelling_is_an_error(bad: str) -> None:
    with pytest.raises(feed.FeedError):
        feed.parse_date_ms(bad)


def test_the_date_is_read_as_utc() -> None:
    assert feed.parse_date_ms("2024/01/01 (Mon) 09:00") == 1704099600000
    assert feed.parse_date_ms("2024/01/01 (Mon) 09:01") - feed.parse_date_ms("2024/01/01 (Mon) 09:00") == 60_000


def _question(turns: list[tuple[str, str]]) -> Question:
    session = Session("s1", "2024/01/01 (Mon) 09:00", tuple(Turn(role, content, False) for role, content in turns))
    return Question("qa", "single-session-assistant", "q?", "2024/01/02 (Tue) 09:00", "a", False, frozenset({"s1"}), (session,))


def test_an_assistant_turn_with_no_user_turn_before_it_gets_an_empty_user_line_and_is_listed() -> None:
    """8% of LongMemEval-S sessions open with an assistant greeting (1,942 of 23,867). The feed keeps the text and adds an empty user line half a second before it."""
    built = feed.mode1(_question([("assistant", "Hello, how can I help?"), ("user", "Hi"), ("assistant", "Sure"), ("assistant", "Anything else?")]))
    rows = [json.loads(line) for line in built.files["turns.jsonl"].splitlines()]
    assert [(r["role"], r["content"]) for r in rows] == [
        ("user", ""), ("assistant", "Hello, how can I help?"), ("user", "Hi"), ("assistant", "Sure"), ("user", ""), ("assistant", "Anything else?"),
    ]
    start = feed.parse_date_ms("2024/01/01 (Mon) 09:00")
    assert rows[0]["timestamp"] == start - 500 and rows[1]["timestamp"] == start  # the real turn keeps its date + k seconds
    assert built.padded == ("s1 turn 0 (empty user line added)", "s1 turn 3 (empty user line added)")


def test_sessions_that_share_a_start_time_are_stamped_one_after_the_other() -> None:
    """Tie A ends at 09:00:00.500 (its padded reply); Tie B has the same start time, so it starts 1 s after that (09:00:01.500) instead of counting up from 09:00:00 again."""
    lines, _ = feed.mode1_lines(load_questions(ORDER)["o1"])
    stamps = [line.timestamp for line in lines]
    tie_a_last, tie_b_first = 1704445200500, 1704445201500
    assert tie_a_last in stamps and stamps[stamps.index(tie_a_last) + 1] == tie_b_first
    assert stamps == sorted(stamps)
