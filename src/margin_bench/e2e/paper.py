"""The paper-oracle reference arm: the LongMemEval authors' own reader prompt over the evidence sessions, sent as ONE chat call to the answering llama-server.

It is outside Margin (no store, no tools, no compaction) and carries dates, as the paper does: `Session Date:` per session and `Current Date:` before the
question. It anchors our numbers to the paper's protocol and is labelled so in every table (docs/plans/longmemeval-adapter.md section 3).

The prompt is built as `prepare_prompt` in LongMemEval `src/generation/run_generation.py` (commit 9e0b455f) does for `oracle-session`, `history_format=json`,
`useronly=false`, `cot=false`, no retrieval: the evidence sessions sorted by date string (stable), each as `### Session N:` / `Session Date:` / `Session Content:` and the
turns as `json.dumps([{"role", "content"}, ...])` (the `has_answer` flag removed), then the question date and the question. One user message, temperature 0.
Thinking is the model's default (nothing is sent to change it), as in the Margin arms.

Lost in the Middle (question type `nq-single` or `nq-bundle`, longctx/litm_original.py) has three paper-style arms here, all outside Margin and all the paper's own QA templates:
`paper-closedbook` (the question only), `paper-oracle` (only the gold document, `Document [1]`) and `paper-full` (every document of the feed in the feed's order). The documents are read back
from the fed turns (the user turns ARE the paper's `Document [k](Title: ...) text` strings), the question is the bare NQ question, `max_tokens` is the paper's 100 (`--paper-max-tokens`).
"""

from __future__ import annotations

import json
import random
import time
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime

from margin_bench.longctx import litm_original as litm
from margin_bench.retrieval.longmemeval import Question

from .arms import ArmError, est_tokens, oracle_question
from .jsonx import as_dict, as_list, get_int, get_str
from .results import SCHEMA, Key, Result
from .runner import Context
from .servers import SEED, Servers

TEMPLATE = ("I will give you several history chats between you and a user. Please answer the question based on the relevant chat history.\n\n\n"
            "History Chats:\n\n{}\n\nCurrent Date: {}\nQuestion: {}\nAnswer:")
MAX_TOKENS = 4096
LITM_MAX_TOKENS = 4096  # Lost in the Middle: the paper limits generation to 100 new tokens for non-reasoning models; our reader thinks first, so the limit covers thinking plus answer (the paper's 100 is `--paper-max-tokens 100`)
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


PAPER_ARMS = ("paper-oracle", "paper-closedbook", "paper-full", "paper-closedbook-suffix", "paper-full-suffix")
LITM_ARMS = ("paper-closedbook", "paper-full", "paper-closedbook-suffix", "paper-full-suffix")  # the arms that exist only for Lost in the Middle
SUFFIX_ARMS = ("paper-closedbook-suffix", "paper-full-suffix")  # the suffix control: the same prompt, but the question is asked as Margin's arms ask it, `<q>? Answer in a few words.`
ONCE_PER_QUESTION = ("paper-closedbook", "paper-oracle", "paper-closedbook-suffix")  # the same prompt at all five positions: run for the position-0 id only


def is_litm(question: Question) -> bool:
    return question.type.startswith("nq-")


def litm_prompt(question: Question, arm: str) -> str:
    """The paper's prompt for one Lost in the Middle question: closed book, the gold document alone, or every document of the feed in order."""
    bare = question.text if arm in SUFFIX_ARMS else litm.bare_question(question.text)  # the suffix arms ask exactly what Margin's arms ask
    if arm in ("paper-closedbook", "paper-closedbook-suffix"):
        return litm.fill_closedbook(bare)
    documents = [(t.content, t.has_answer) for s in question.sessions for t in s.turns if t.role == "user"]
    if arm in ("paper-full", "paper-full-suffix"):
        return litm.fill_qa(bare, [d for d, _ in documents])
    gold = [d for d, flag in documents if flag]
    if len(gold) != 1:
        raise ArmError(f"{question.id}: expected exactly one gold document in the feed, found {len(gold)}")
    return litm.fill_qa(bare, [litm.DOCUMENT.sub("Document [1]", gold[0], count=1)])  # the oracle file holds that one passage as Document [1]


def base_id(question: Question) -> str:
    """The id of the NQ question behind a single-form feed (`lo-q0012-p09` -> `lo-q0012`); any other id is its own."""
    return question.id[:-4] if question.type == "nq-single" else question.id


def control_ids(questions: list[Question], count: int) -> frozenset[str]:
    """`count` questions (all five positions of each) for the suffix control, chosen by a fixed seed from the ones given, so every invocation selects the same ones."""
    bases = sorted({base_id(q) for q in questions if is_litm(q)})
    return frozenset(random.Random("suffix-control").sample(bases, min(count, len(bases))))


def wanted(question: Question, arm: str, control: frozenset[str] | None = None) -> bool:
    """Is this (question, paper arm) worth a call? The closed-book and the oracle prompts are the same at all five positions of a Lost in the Middle question, so they run once, for the position-0
    id. The suffix control runs only for the questions of `control` when one is given (`--control-sample`)."""
    if arm in ONCE_PER_QUESTION and question.type == "nq-single" and not question.id.endswith("-p00"):
        return False
    return not (arm in SUFFIX_ARMS and control is not None and base_id(question) not in control)


def prompt_tokens(question: Question, arm: str) -> int:
    return est_tokens(prompt_for(question, arm))


def prompt_for(question: Question, arm: str) -> str:
    if is_litm(question):
        return litm_prompt(question, arm)
    if arm != "paper-oracle":
        raise ArmError(f"arm {arm} exists only for Lost in the Middle questions; {question.id} is a LongMemEval question")
    return prompt(question)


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


def run_question(ctx: Context, question: Question, window: int, servers: Servers, arm: str = "paper-oracle") -> Result:
    """A paper-style arm of one question: one call, one result file (same schema and resume as the other arms)."""
    key = Key(question.id, 1, window, arm, ctx.background_jobs)
    started = datetime.now(UTC).isoformat(timespec="seconds")
    text = prompt_for(question, arm)
    limit = ctx.paper_max_tokens if ctx.paper_max_tokens is not None else LITM_MAX_TOKENS if is_litm(question) else MAX_TOKENS
    reply = ask(servers.chat_url, text, limit)
    result = Result(
        schema=SCHEMA, run_id=ctx.run_id, config_hash=ctx.config_hash, run_start=started, qid=question.id, qtype=question.type, abstention=question.abstention,
        mode=1, window=window, arm=arm, repeat=key.repeat, background_jobs=ctx.background_jobs, answer=reply.answer,
        exit="length" if reply.finish_reason == "length" else "done" if reply.answer else "empty_answer", cli_exit_code=0, tool_calls=[], compactions=[], compaction_failed=0, feed_events=0, padded_turns=[],
        prompt_n=reply.prompt_n, predicted_n=reply.predicted_n, request_hashes=[], ms={"feed": 0, "ask": reply.ms}, versions=dict(ctx.versions),
        feed="paper-prompt", notes=[("outside Margin: the Lost in the Middle paper's QA prompt, " + arm if is_litm(question) else "outside Margin: the paper's dated reader prompt over the evidence sessions"), f"prompt chars {len(text)}", f"max_tokens {limit}", *([f"finish_reason length: the limit of {limit} tokens was reached (reasoning tokens {reply.reasoning_tokens})"] if reply.finish_reason == "length" else [])],
        finish_reason=reply.finish_reason, reasoning_tokens=reply.reasoning_tokens,
    )
    ctx.store.write(key, result)
    return result
