"""The deterministic pre-check: number words, dates, abstention phrases (C-434, slice S2). Every case is hand-written."""

from __future__ import annotations

import pytest

from margin_bench.e2e.judge.normalise import normalise
from margin_bench.e2e.judge.precheck import precheck

SSU = "single-session-user"

CASES = [
    # (type, gold, response, abstention, expected)
    (SSU, "Lisbon", "You live in Lisbon now.", False, "yes"),
    (SSU, "5", "You have five cats.", False, "yes"),
    (SSU, "five", "That is 5 cats.", False, "yes"),
    ("multi-session", "twenty-one", "He is 21 years old.", False, "yes"),
    ("multi-session", "$1,200", "It cost 1200 dollars.", False, "yes"),
    ("multi-session", "1200", "About twelve hundred.", False, "yes"),
    ("multi-session", "2023", "In two thousand twenty three.", False, "yes"),
    (SSU, "1", "I have 10 cats.", False, "undecided"),
    (SSU, "the blue car", "A Blue Car!", False, "yes"),
    (SSU, "March 5, 2023", "It was on 2023-03-05.", False, "yes"),
    (SSU, "5 March", "March 5th, 2023 at noon.", False, "yes"),
    (SSU, "2023/03/05", "On the 5th of March, 2023.", False, "yes"),
    (SSU, "March 2023", "On March 12, 2023.", False, "yes"),
    (SSU, "March 6, 2023", "On March 5, 2023.", False, "undecided"),
    ("temporal-reasoning", "18 days", "It was 19 days.", False, "undecided"),
    (SSU, "Lisbon", "", False, "no"),
    (SSU, "Lisbon", "I don't know where you live.", False, "no"),
    (SSU, "Lisbon", "Probably somewhere in Spain.", False, "undecided"),
    (SSU, "No pet name was ever given", "I do not have any information about that.", True, "yes"),
    (SSU, "x", "That was not mentioned in our chats.", True, "yes"),
    (SSU, "x", "I don’t know.", True, "yes"),
    (SSU, "x", "There is no information on that.", True, "yes"),
    (SSU, "x", "It was in Paris.", True, "undecided"),
    (SSU, "x", "", True, "no"),
    ("single-session-preference", "Prefers jazz and quiet places", "Try a quiet jazz bar.", False, "undecided"),
    ("multi-session", "a long gold answer with many words in it", "something", False, "undecided"),
]


@pytest.mark.parametrize("qtype,gold,response,abstention,expected", CASES)
def test_precheck(qtype: str, gold: str, response: str, abstention: bool, expected: str) -> None:
    assert precheck(qtype, gold, response, abstention).decision == expected


def test_normalise_by_hand() -> None:
    assert normalise("Twenty-One apples, and THE pears!") == ["21", "apples", "and", "pears"]
    assert normalise("2,500 people") == ["2500", "people"]
    assert normalise("one two") == ["1", "2"]  # two separate numbers stay two
    assert normalise("Mother’s Day") == ["mothers", "day"]
    assert normalise("Sept 3rd") == ["d:--09-03"]
    assert normalise("5th of March 2023") == ["d:2023-03-05"]
    assert normalise("03/05/2023") == ["03", "05", "2023"]  # month-first or day-first is a guess: not a date
