"""The paper-oracle reference arm: the LongMemEval authors' own reader prompt over the evidence sessions, sent as ONE chat call to the answering llama-server.

It is outside Margin (no store, no tools, no compaction) and carries dates, as the paper does: `Session Date:` per session and `Current Date:` before the
question. It anchors our numbers to the paper's protocol and is labelled so in every table (docs/plans/longmemeval-adapter.md section 3).

The prompt is built as `prepare_prompt` in LongMemEval `src/generation/run_generation.py` (commit 9e0b455f) does for `oracle-session`, `history_format=json`,
`useronly=false`, `cot=false`, no retrieval: the evidence sessions sorted by date string (stable), each as `### Session N:` / `Session Date:` / `Session Content:` and the
turns as `json.dumps([{"role", "content"}, ...])` (the `has_answer` flag removed), then the question date and the question. One user message, temperature 0.
Thinking is the model's default (nothing is sent to change it), as in the Margin arms.

A lane (lanes.py) can add more arms of the same kind, "single-call arms": one prompt, one chat call, one result file. `is_single_call(arm)` is true for `paper-oracle` and for those; a question a lane
claims gets its prompt from the lane, for every single-call arm including `paper-oracle`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime

from margin_bench.retrieval.longmemeval import Question

from . import lanes
from .arms import ArmError, est_tokens, oracle_question
from .jsonx import as_dict, as_list, get_int, get_str
from .results import SCHEMA, Key, Result
from .runner import Context
from .servers import SEED, Servers

TEMPLATE = ("I will give you several history chats between you and a user. Please answer the question based on the relevant chat history.\n\n\n"
            "History Chats:\n\n{}\n\nCurrent Date: {}\nQuestion: {}\nAnswer:")
MAX_TOKENS = 4096
TIMEOUT = 3600.0


def history_string(question: Question) -> str:
    ordered = sorted(oracle_question(question).sessions, key=lambda s: s.date)  # the paper sorts by the date string; sorted() is stable
    out = ""
    for number, session in enumerate(ordered, start=1):
        turns = [{"role": t.role, "content": t.content} for t in session.turns]
        out += f"\n### Session {number}:\nSession Date: {session.date}\nSession Content:\n\n{json.dumps(turns)}\n"
    return out


def prompt(question: Question) -> str:
    return TEMPLATE.format(history_string(question), question.date, question.text)


BUILTIN_ARM = "paper-oracle"


def single_call_arms() -> tuple[str, ...]:
    return (BUILTIN_ARM, *lanes.arm_names())


def is_single_call(arm: str) -> bool:
    return arm == BUILTIN_ARM or arm in lanes.arm_names()


def drops_alone(question: Question, arm: str) -> bool:
    """When this arm fails twice on this question, is only the arm dropped (True) or the whole (question, mode, window) cell (False)? A lane's single-call arms, and `paper-oracle` on a lane's question,
    have no feed and share nothing with the Margin arms, so they drop alone. `paper-oracle` on a LongMemEval question keeps the cell rule it always had."""
    lane = lanes.lane_of(question)
    return lane is not None and lane.prompt is not None and (arm in lane.arms or arm == BUILTIN_ARM)


def prompt_for(question: Question, arm: str) -> str:
    """The prompt of one single-call arm for one question: the lane's when a lane claims the question, else the LongMemEval reader prompt (`paper-oracle` only)."""
    lane = lanes.lane_of(question)
    if lane is not None and lane.prompt is not None:
        return lane.prompt(question, arm)
    if arm != BUILTIN_ARM:
        raise ArmError(f"arm {arm} belongs to a lane and {question.id} is not one of its questions")
    return prompt(question)


def prompt_tokens(question: Question, arm: str) -> int:
    """The prompt's size in estimated tokens: chars / 3.5, or the lane's own `chars_per_token` for its questions."""
    text = prompt_for(question, arm)
    lane = lanes.lane_of(question)
    return est_tokens(text) if lane is None or lane.chars_per_token is None else math.ceil(len(text) / lane.chars_per_token)


def wanted(question: Question, arm: str, control: frozenset[str] | None = None) -> bool:
    """Is this (question, single-call arm) worth a call? Every pair is, unless the question's lane says otherwise (e.g. one call where the prompt is the same for all variants of a question)."""
    lane = lanes.lane_of(question)
    return True if lane is None or lane.wanted is None else lane.wanted(question, arm, control)


def control_ids(questions: list[Question], count: int) -> frozenset[str]:
    """The ids the lanes' control arms run on: each lane picks `count` of its own questions (fixed seed, so every invocation selects the same ones)."""
    chosen: set[str] = set()
    for lane in lanes.lanes():
        if lane.control is not None:
            chosen |= lane.control([q for q in questions if lane.claims(q)], count)
    return frozenset(chosen)


def sample_ids(ids: list[str], count: int, seed: str) -> frozenset[str]:
    """A helper for a lane's `control`: `count` of the sorted `ids` by a fixed seed."""
    return frozenset(random.Random(seed).sample(sorted(set(ids)), min(count, len(set(ids)))))


def limit_for(ctx_limit: int | None, question: Question) -> int:
    lane = lanes.lane_of(question)
    return ctx_limit if ctx_limit is not None else lane.max_tokens if lane is not None and lane.max_tokens is not None else MAX_TOKENS


def check_single_call(questions: list[Question], arms: list[str], windows: list[int], answer_limit: int | None, control: frozenset[str] | None = None) -> None:
    """Refuse, before anything starts, a run whose single-call arms cannot work: a lane's questions need ONE window (the arms do not depend on it, but results are keyed by it, so a second window
    would repeat every call) and every prompt plus the answer limit must fit it. Questions no lane claims are not checked (the LongMemEval `paper-oracle` has always run unchecked)."""
    for arm in (a for a in arms if a in lanes.arm_names()):
        stray = next((q.id for q in questions if (lane := lanes.lane_of(q)) is None or arm not in lane.arms), None)
        if stray is not None:
            raise SystemExit(f"arm {arm} belongs to a lane and {stray} is not one of that lane's questions: run it on the lane's converted file only")
    claimed = [q for q in questions if lanes.lane_of(q) is not None]
    wanted_arms = [a for a in arms if is_single_call(a)]
    if not claimed or not wanted_arms:
        return
    if len(set(windows)) > 1:
        raise SystemExit("the single-call arms do not depend on the window: run them in ONE invocation at one window (they are keyed by window, so a second window would repeat every call)")
    for arm in wanted_arms:
        needs = [(prompt_tokens(q, arm), q.id, limit_for(answer_limit, q)) for q in claimed if wanted(q, arm, control)]
        worst = max(needs, default=(0, "", 0))
        for window in windows:
            over = sum(1 for n, _, limit in needs if n + limit > window)
            if over:
                raise SystemExit(f"{arm}: {over} of {len(needs)} prompts plus the answer limit ({worst[2]} tokens for the largest) do not fit the window {window} (the largest, {worst[1]}, is about {worst[0]} tokens): use a larger --window or a smaller --paper-max-tokens")


def preflight(questions: list[Question], arms: list[str], args: argparse.Namespace, control: frozenset[str] | None) -> str:
    """The checks of a run with single-call arms: the generic fit check, then each claiming lane's own `preflight`; returns the lines to print."""
    check_single_call(questions, arms, list(args.window), args.paper_max_tokens, control)
    notes = [lane.preflight([q for q in questions if lane.claims(q)], arms, args, control) for lane in lanes.lanes() if lane.preflight is not None and any(lane.claims(q) for q in questions)]
    return "\n".join(n for n in notes if n)


@dataclass(frozen=True)
class Reply:
    answer: str
    prompt_n: int
    predicted_n: int
    ms: int
    finish_reason: str = ""
    reasoning_tokens: int = 0


def ask(chat_url: str, text: str, max_tokens: int = MAX_TOKENS, timeout: float = TIMEOUT) -> Reply:
    body = {"messages": [{"role": "user", "content": text}], "temperature": 0, "seed": SEED, "max_tokens": max_tokens, "stream": False}
    request = urllib.request.Request(f"{chat_url}/v1/chat/completions", data=json.dumps(body).encode(), headers={"content-type": "application/json"}, method="POST")
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        reply = as_dict(json.loads(response.read()), "chat reply")
    ms = int((time.monotonic() - started) * 1000)
    choices = as_list(reply.get("choices"), "choices")
    message = as_dict(as_dict(choices[0], "choice").get("message"), "message") if choices else {}
    usage = as_dict(reply.get("usage", {}), "usage")
    details = usage.get("completion_tokens_details")
    reported = get_int(as_dict(details, "usage details"), "reasoning_tokens") if isinstance(details, dict) else 0
    thinking = get_str(message, "reasoning_content")
    choice = as_dict(choices[0], "choice") if choices else {}
    return Reply(get_str(message, "content").strip(), get_int(usage, "prompt_tokens"), get_int(usage, "completion_tokens"), ms, get_str(choice, "finish_reason"), reported or est_tokens(thinking))


def run_question(ctx: Context, question: Question, window: int, servers: Servers, arm: str = BUILTIN_ARM) -> Result:
    """A single-call arm of one question: one call, one result file (same schema and resume as the other arms)."""
    key = Key(question.id, 1, window, arm, ctx.background_jobs)
    started = datetime.now(UTC).isoformat(timespec="seconds")
    text = prompt_for(question, arm)
    limit = limit_for(ctx.paper_max_tokens, question)
    reply = ask(servers.chat_url, text, limit)
    lane = lanes.lane_of(question)
    named = (lane.describe or f"the {lane.name} lane's single-call prompt") if lane is not None else ""
    outside = f"outside Margin: {named}, {arm}" if lane is not None else "outside Margin: the paper's dated reader prompt over the evidence sessions"
    result = Result(
        schema=SCHEMA, run_id=ctx.run_id, config_hash=ctx.config_hash, run_start=started, qid=question.id, qtype=question.type, abstention=question.abstention,
        mode=1, window=window, arm=arm, repeat=key.repeat, background_jobs=ctx.background_jobs, answer=reply.answer,
        exit="length" if lane is not None and reply.finish_reason == "length" else "done" if reply.answer else "empty_answer", cli_exit_code=0, tool_calls=[], compactions=[], compaction_failed=0, feed_events=0, padded_turns=[],
        prompt_n=reply.prompt_n, predicted_n=reply.predicted_n, request_hashes=[], ms={"feed": 0, "ask": reply.ms}, versions=dict(ctx.versions),
        feed="paper-prompt", notes=[outside, f"prompt chars {len(text)}", *([f"max_tokens {limit}"] if lane is not None else []),
                                    *([f"finish_reason length: the limit of {limit} tokens was reached (reasoning tokens {reply.reasoning_tokens})"] if lane is not None and reply.finish_reason == "length" else [])],
        finish_reason=reply.finish_reason if lane is not None else "", reasoning_tokens=reply.reasoning_tokens if lane is not None else 0,
    )
    ctx.store.write(key, result)
    return result
