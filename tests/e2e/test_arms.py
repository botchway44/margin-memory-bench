"""The floor and oracle feeds and the paper prompt, against hand-worked values (C-434, slice S3). No margin-cli, no model."""

from __future__ import annotations

import json

import pytest

from margin_bench.e2e import arms, paper
from margin_bench.e2e import feed as feedmod
from margin_bench.e2e.testing import compact_raw, paper_question, question_of
from margin_bench.retrieval.longmemeval import Question

# compact_raw: user turn 1250 chars -> ceil(1250 / 3.5) = 358 tokens, assistant turn 700 chars -> 200; one pair = 558 tokens, sessions c1..cN dated 2024/01/01..N.


def test_token_estimate_is_ceil_of_chars_over_3_5() -> None:
    assert [arms.est_tokens("x" * n) for n in (0, 1, 3, 4, 7, 1250, 700)] == [0, 1, 1, 2, 2, 358, 200]  # 3/3.5 -> 1, 4/3.5 -> 2, 7/3.5 = 2, 1250/3.5 = 357.14 -> 358


# budget = 0.6 x W; whole pairs of 558 tokens, newest first.
#   W=512  -> 307.2   -> 0 pairs      W=1024 -> 614.4  -> 1 pair (558)
#   W=2048 -> 1228.8  -> 2 pairs (1116; 3 pairs = 1674)
#   W=4096 -> 2457.6  -> 4 pairs (2232; 5 pairs = 2790)
#   W=65536 -> 39321.6 -> all 7 (3906)
@pytest.mark.parametrize("window,kept", [(512, 0), (1024, 1), (2048, 2), (4096, 4), (65536, 7)])
def test_floor_keeps_the_newest_whole_pairs_that_fit_in_0_6_of_the_window(window: int, kept: int) -> None:
    question = question_of(compact_raw(7))
    pairs = arms.floor_pairs(question, window, overhead=0)
    assert len(pairs) == kept
    assert [p[0].content.split()[1] for p in pairs] == [str(n) for n in range(7 - kept + 1, 8)]  # "user 6", "user 7": the NEWEST sessions, oldest of them first
    assert sum(arms.est_tokens(a.content) + arms.est_tokens(b.content) for a, b in pairs) * 10 <= 6 * window  # and never above 0.6 x W


def test_floor_never_goes_over_the_budget_by_one_token() -> None:
    """The boundary, exactly: two pairs cost 1116 tokens, so the window where 0.6 x W = 1116 is W = 1860 (1116 * 10 = 6 * 1860 passes); W = 1859 (1115.4) does not."""
    question = question_of(compact_raw(7))
    assert len(arms.floor_pairs(question, 1860, 0)) == 2 and len(arms.floor_pairs(question, 1859, 0)) == 1


def test_floor_feed_is_one_chat_with_the_kept_turns_and_the_search_flag_off() -> None:
    question = question_of(compact_raw(7))
    built = arms.floor_feed(question, 2048, overhead=0)
    assert built.mode == 1 and built.question_chat == feedmod.neutral_tag("cq", "floor") and built.ingests == ((built.question_chat, "turns.jsonl"),) and built.seed_file is None
    rows = [json.loads(line) for line in built.files["turns.jsonl"].splitlines()]
    assert [r["role"] for r in rows] == ["user", "assistant", "user", "assistant"]
    assert rows[0]["content"].startswith("user 6") and rows[2]["content"].startswith("user 7")
    assert arms.ask_flags("floor") == ["--no-search-chats"] and arms.ask_flags("margin") == [] == arms.ask_flags("oracle")
    assert arms.feed_for(question, 1, 2048, "floor").ingests == ()  # with the default 3,000-token overhead a 2048 window holds nothing (0.7 x 2048 - 3000 < 0)


def test_floor_with_nothing_that_fits_asks_in_an_empty_seeded_chat() -> None:
    question = question_of(compact_raw(7))
    built = arms.floor_feed(question, 512, overhead=0)
    assert built.ingests == () and built.seed_file == "seed.jsonl"
    seed = [json.loads(line) for line in built.files["seed.jsonl"].splitlines()]
    assert len(seed) == 1 and seed[0]["id"] == feedmod.neutral_tag("cq", "floor") and seed[0]["messages"] == []


def test_oracle_feeds_only_the_evidence_sessions_as_mode_1() -> None:
    raw = compact_raw(7)
    raw[0]["answer_session_ids"] = ["c2", "c5"]
    question = question_of(raw)
    oracle = arms.oracle_question(question)
    assert [s.id for s in oracle.sessions] == ["c2", "c5"] and oracle.gold == question.gold
    built = arms.feed_for(question, 1, 65536, "oracle")
    rows = [json.loads(line) for line in built.files["turns.jsonl"].splitlines()]
    assert len(rows) == 4 and rows[0]["content"].startswith("user 2") and rows[2]["content"].startswith("user 5")
    assert built == feedmod.mode1(oracle, "oracle") and built.question_chat == feedmod.neutral_tag("cq", "oracle")


def test_reference_arms_run_in_mode_1_only_and_unknown_arms_are_refused() -> None:
    question = question_of(compact_raw(2))
    for arm in ("floor", "oracle", "paper-oracle"):
        assert arms.uses_modes(arm) == (1,)
    assert arms.uses_modes("margin") == (1, 2)
    with pytest.raises(arms.ArmError):
        arms.feed_for(question, 2, 4096, "floor")
    with pytest.raises(arms.ArmError):
        arms.uses_modes("hybrid-not-built")
    with pytest.raises(arms.ArmError):
        arms.feed_for(question, 1, 4096, "paper-oracle")


def flagged(sessions: int, evidence: list[int]) -> Question:
    raw = compact_raw(sessions)
    turns_per_session = raw[0]["haystack_sessions"]
    assert isinstance(turns_per_session, list)
    for n in evidence:
        turns_per_session[n - 1][0]["has_answer"] = True
    return question_of(raw)


def test_evidence_live_means_every_flagged_turn_is_inside_the_floors_window() -> None:
    # W=2048 with no overhead keeps the pairs of c6 and c7 (see above).
    assert arms.evidence_live(flagged(7, [7]), 2048, overhead=0) is True
    assert arms.evidence_live(flagged(7, [6, 7]), 2048, overhead=0) is True
    assert arms.evidence_live(flagged(7, [5]), 2048, overhead=0) is False
    assert arms.evidence_live(flagged(7, [5, 7]), 2048, overhead=0) is False  # one folded turn is enough
    assert arms.evidence_live(flagged(7, [1]), 65536) is True  # a big window holds everything
    assert arms.evidence_live(question_of(compact_raw(7)), 2048, overhead=0) is None  # no turn carries the flag


# The floor's real budget is min(0.6 x W, 0.7 x W - 3000) tokens:
#   W=16384: min(9830.4, 11468.8 - 3000 = 8468.8) = 8468 -> 15 pairs of 558 (8370; 16 pairs = 8928)
#   W=32768: min(19660.8, 22937.6 - 3000 = 19937.6) = 19660 -> 35 pairs fit, so all 31 of compact_raw(31) (17298)
#   W=65536: min(39321.6, 42875.2...) -> all.   W=4096: 0.7 x W = 2867 < 3000 -> budget 0 -> nothing fits.
@pytest.mark.parametrize("window,budget,kept", [(16384, 8468, 15), (32768, 19660, 31), (65536, 39321, 31), (4096, 0, 0)])
def test_floor_budget_leaves_room_for_the_ask_so_the_request_stays_under_the_fold_point(window: int, budget: int, kept: int) -> None:
    assert arms.floor_budget(window) == budget
    assert len(arms.floor_pairs(question_of(compact_raw(31)), window)) == kept
    assert budget + arms.FLOOR_OVERHEAD_TOKENS <= 7 * window // 10 or budget == 0  # request = fed turns + overhead never passes 0.7 x W
    assert budget * 10 <= 6 * window


def test_paper_prompt_equals_the_hand_written_reader_prompt() -> None:
    """LongMemEval run_generation.py (9e0b455f), oracle-session, json history, no cot: the two evidence sessions by date, the has_answer flag removed, ensure_ascii json."""
    expected = (
        "I will give you several history chats between you and a user. Please answer the question based on the relevant chat history.\n\n\nHistory Chats:\n\n"
        '\n### Session 1:\nSession Date: 2024/01/01 (Mon) 09:00\nSession Content:\n\n[{"role": "user", "content": "x"}, {"role": "assistant", "content": "ok"}]\n'
        '\n### Session 2:\nSession Date: 2024/01/02 (Tue) 09:00\nSession Content:\n\n[{"role": "user", "content": "hi caf\\u00e9"}, {"role": "assistant", "content": "ok"}]\n'
        "\n\nCurrent Date: 2024/02/01 (Thu) 10:00\nQuestion: Where?\nAnswer:"
    )
    assert paper.prompt(paper_question()) == expected
    assert "has_answer" not in expected and "skip me" not in expected


def test_paper_prompt_keeps_the_dataset_order_for_sessions_at_the_same_time() -> None:
    raw = [{"question_id": "tie", "question_type": "multi-session", "question": "Q?", "question_date": "2024/02/01 (Thu) 10:00", "answer": "A",
            "haystack_session_ids": ["z", "m"], "haystack_dates": ["2024/01/01 (Mon) 09:00"] * 2, "answer_session_ids": ["z", "m"],
            "haystack_sessions": [[{"role": "user", "content": "first in file"}], [{"role": "user", "content": "second in file"}]]}]
    text = paper.history_string(question_of(raw))
    assert text.index("first in file") < text.index("second in file")
