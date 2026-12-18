"""The deterministic pre-check: yes, no or undecided, with the reason, before any model is asked.

When the gold answer is short (a number, a date, or at most SHORT_WORDS words after normalising), both texts are normalised (normalise.py) and the gold tokens are
looked for as a run inside the response. That settles `yes`. A miss decides nothing, because a paraphrase is legal; the one exception is `no` for an empty response
and for a plain refusal ("I don't know ...", at most REFUSAL_TOKENS tokens, no gold inside) answering a question that has an answer. An abstention question
(id contains "_abs") is `yes` when the response uses a fixed "not mentioned / no information / I don't know" phrase, otherwise undecided. The preference
type (a rubric, not an answer) and every long gold answer are always undecided.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .normalise import contains, normalise

SHORT_WORDS = 4
REFUSAL_TOKENS = 30
ABSTAIN = re.compile(
    r"\b(?:not (?:been )?mentioned|(?:never|didnt|did not|hasnt|has not|havent|have not) (?:mention|told|said|specif|provid|shar)\w*"
    r"|no (?:such )?(?:information|record|mention|data|details?)\b|not enough (?:information|details?)|(?:insufficient|incomplete) information"
    r"|(?:do|did|does|have|has) not (?:know|have|see|find|recall|contain|any)|(?:dont|didnt|doesnt|havent|hasnt) (?:know|have|see|find|recall|contain|any)"
    r"|(?:cannot|cant|unable to) (?:find|determine|tell|answer|say)|unanswerable|no way to (?:know|tell))"
)


@dataclass(frozen=True)
class PreCheck:
    decision: str  # "yes" | "no" | "undecided"
    reason: str


def refusal(text: str) -> bool:
    return ABSTAIN.search(text.lower().replace("'", "").replace("’", "")) is not None


def precheck(question_type: str, gold: str, response: str, abstention: bool) -> PreCheck:
    if not response.strip():
        return PreCheck("no", "empty response")
    if abstention:
        return PreCheck("yes", "abstention phrase") if refusal(response) else PreCheck("undecided", "abstention: no fixed phrase")
    if question_type == "single-session-preference":
        return PreCheck("undecided", "rubric, not an answer")
    gold_tokens, seen = normalise(gold), normalise(response)
    if not gold_tokens or len(gold_tokens) > SHORT_WORDS:
        return PreCheck("undecided", "gold answer is not short")
    if contains(seen, gold_tokens):
        return PreCheck("yes", "gold answer found in the response")
    if refusal(response) and len(seen) <= REFUSAL_TOKENS:
        return PreCheck("no", "plain refusal, gold answer absent")
    return PreCheck("undecided", "short gold answer not found literally")
