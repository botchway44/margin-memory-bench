"""The arms of the end-to-end run and what each one feeds (docs/plans/longmemeval-adapter.md section 3).

    margin        the haystack, fed through margin-cli's own memory path (S1: Mode 1 or Mode 2); searches are the store's FTS5
    hybrid        the same feed and the same store, but the replies of `notebook_search` and `search_chats` are re-ranked by FTS5 + bge-small (RRF) in a proxy (S4, hybrid.py)
    hybrid-product the same feed again, asked from a copy of the same fed store, but the store itself searches by FTS5 + bge-small (`MARGIN_SEARCH=hybrid`, `--embedding-url`): no proxy (product.py)
    floor         NO memory path: one chat holding only the newest turns that fit in the window, and `--no-search-chats`. Whole user/assistant pairs, newest first,
                  while their estimated tokens stay at or below min(0.6 x W, 0.7 x W - 3000) (ceil(chars / 3.5) per turn, the CLI's own estimate), so `ask` does not
                  compact. The plan says 0.6 x W; at 16K the system text, tools and question (about 2,100 tokens in the scripted stack, 3,000 allowed for the real
                  tool definitions) push 0.6 x W over the 0.7 x W point where margin-cli folds the request, so there the second term applies. At 32K and 64K it never does.
                  When not even one pair fits, the chat is empty.
    oracle        Margin with only the EVIDENCE sessions (`answer_session_ids`), fed as Mode 1 and asked the same way: the ceiling for this model in Margin's request shape
    paper-oracle  outside Margin: the paper's reader prompt over the evidence sessions, one llama-server call (paper.py)
    paper-closedbook-suffix, paper-full-suffix   the same two, but asked as Margin's arms ask (`<q>? Answer in a few words.`): the suffix control
    paper-closedbook, paper-full   Lost in the Middle only: the paper's closed-book prompt, and all 20 documents in the paper's QA prompt (paper.py)

The three reference arms do not depend on the Mode (floor and oracle are one chat), so they always run as Mode 1.
"""

from __future__ import annotations

import json
from dataclasses import replace

from margin_bench.retrieval.longmemeval import Question

from . import feed as feedmod
from .feed import Feed, Line, parse_date_ms

ARMS = ("margin", "hybrid", "hybrid-product", "floor", "oracle", "paper-oracle", "paper-closedbook", "paper-full", "paper-closedbook-suffix", "paper-full-suffix")
MEMORY_ARMS = ("margin", "hybrid", "hybrid-product")  # fed the whole haystack, in either Mode
REFERENCE_ARMS = ("floor", "oracle", "paper-oracle", "paper-closedbook", "paper-full", "paper-closedbook-suffix", "paper-full-suffix")
FLOOR_SHARE_TENTHS = 6  # 0.6 x W, the plan's rule
FOLD_SHARE_TENTHS = 7  # margin-cli folds a request above 0.7 x W
FLOOR_OVERHEAD_TOKENS = 3000  # room kept for what `ask` adds: system text, principles, tool definitions, the question (2,123 measured with the scripted tools; the pilot must re-measure)


class ArmError(ValueError):
    """An arm asked for something it cannot do (an unknown arm, a reference arm in Mode 2)."""


def est_tokens(text: str) -> int:
    """ceil(chars / 3.5), in whole numbers (the app's estimate, core/constants/compaction.ts CHARS_PER_TOKEN)."""
    return -(-len(text) * 2 // 7)


def pairs_of(lines: list[Line]) -> list[tuple[Line, Line]]:
    """The haystack lines as (user, assistant) pairs; `feed._lines` guarantees the lines alternate user, assistant, user, ..."""
    if len(lines) % 2 or any(a.role != "user" or b.role != "assistant" for a, b in zip(lines[::2], lines[1::2])):
        raise ArmError("the haystack lines are not in user/assistant pairs")
    return list(zip(lines[::2], lines[1::2]))


def floor_budget(window: int, overhead: int = FLOOR_OVERHEAD_TOKENS) -> int:
    """Estimated tokens the floor may feed: min(0.6 x W, 0.7 x W - overhead), in whole tokens, never below 0."""
    return max(0, min(FLOOR_SHARE_TENTHS * window, FOLD_SHARE_TENTHS * window - 10 * overhead)) // 10


def floor_pairs(question: Question, window: int, overhead: int = FLOOR_OVERHEAD_TOKENS) -> list[tuple[Line, Line]]:
    """The newest whole pairs whose estimated tokens stay within `floor_budget(window)`, oldest first."""
    pairs = pairs_of(feedmod.mode1_lines(question)[0])
    budget = floor_budget(window, overhead)
    used = 0
    first = len(pairs)
    while first > 0:
        cost = est_tokens(pairs[first - 1][0].content) + est_tokens(pairs[first - 1][1].content)
        if used + cost > budget:
            break
        used += cost
        first -= 1
    return pairs[first:]


def evidence_live(question: Question, window: int, overhead: int = FLOOR_OVERHEAD_TOKENS) -> bool | None:
    """Is every evidence turn (the dataset's `has_answer`) inside the floor's window? None when no turn carries the flag.

    This is the plan's "live at the question" in its simplest, window-only form: what the floor arm would still hold. A memory that compacted earlier may hold less.
    """
    lines, _ = feedmod.mode1_lines(question)
    flagged = [i for i, line in enumerate(lines) if line.has_answer]
    if not flagged:
        return None
    kept = len(floor_pairs(question, window, overhead)) * 2
    return flagged[0] >= len(lines) - kept


def _jsonl(rows: list[dict[str, object]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def floor_feed(question: Question, window: int, overhead: int = FLOOR_OVERHEAD_TOKENS) -> Feed:
    chat = feedmod.neutral_tag(question.feed_key, "floor")
    kept = floor_pairs(question, window, overhead)
    padded = tuple(feedmod.mode1_lines(question)[1])
    if not kept:
        # nothing fits: the question is asked in an empty chat (seeded, because `ingest` of an empty file would make no chat)
        seed = {"id": chat, "workspace": "p-" + chat[2:], "createdAt": parse_date_ms(feedmod.in_date_order(question.sessions)[-1].date) if question.sessions else 0, "messages": []}
        return Feed(1, chat, {"seed.jsonl": _jsonl([seed])}, (), "seed.jsonl", "", {"tag": chat, "chat": chat}, padded)
    rows: list[dict[str, object]] = [{"role": line.role, "content": line.content, "timestamp": line.timestamp} for pair in kept for line in pair]
    return Feed(1, chat, {"turns.jsonl": _jsonl(rows)}, ((chat, "turns.jsonl"),), None, "", {"tag": chat, "chat": chat}, padded)


def notes_for(question: Question, window: int, arm: str) -> list[str]:
    """What the result file records about how the arm's feed was cut."""
    if arm == "floor":
        total = len(feedmod.mode1_lines(question)[0]) // 2
        return [f"floor kept {len(floor_pairs(question, window))} of {total} pairs (newest first, at most {floor_budget(window)} estimated tokens)"]
    if arm == "oracle":
        return [f"oracle fed {len(oracle_question(question).sessions)} evidence session(s) of {len(question.sessions)}"]
    return []


def oracle_question(question: Question) -> Question:
    """The question with only its evidence sessions in the haystack (every session whose id is in `answer_session_ids`, in the dataset's order)."""
    kept = tuple(s for s in question.sessions if s.id in question.gold)
    if not kept:
        raise ArmError(f"{question.id}: none of the answer sessions is in the haystack")
    return replace(question, sessions=kept, feed_id=None)  # each question's evidence differs, so the oracle feed is never shared


def uses_modes(arm: str) -> tuple[int, ...]:
    """The Modes an arm can run in: both for margin and hybrid, Mode 1 only for the reference arms."""
    if arm in MEMORY_ARMS:
        return (1, 2)
    if arm in REFERENCE_ARMS:
        return (1,)
    raise ArmError(f"unknown arm {arm!r}; arms are {ARMS}")


def feed_for(question: Question, mode: int, window: int, arm: str) -> Feed:
    if mode not in uses_modes(arm):
        raise ArmError(f"arm {arm} runs in Mode {uses_modes(arm)[0]} only (got Mode {mode})")
    if arm in MEMORY_ARMS:
        return feedmod.build(question, mode)
    if arm == "floor":
        return floor_feed(question, window)
    if arm == "oracle":
        return feedmod.mode1(oracle_question(question), "oracle")
    raise ArmError(f"arm {arm} is not fed through margin-cli")


def ask_flags(arm: str) -> list[str]:
    return ["--no-search-chats"] if arm == "floor" else []
