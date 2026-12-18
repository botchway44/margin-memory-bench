"""The paper-oracle reference arm: the LongMemEval authors' own reader prompt over the evidence sessions, sent as ONE chat call to the answering llama-server.

It is outside Margin (no store, no tools, no compaction) and carries dates, as the paper does: `Session Date:` per session and `Current Date:` before the
question. It anchors our numbers to the paper's protocol and is labelled so in every table (docs/plans/longmemeval-adapter.md section 3).

The prompt is built as `prepare_prompt` in LongMemEval `src/generation/run_generation.py` (commit 9e0b455f) does for `oracle-session`, `history_format=json`,
`useronly=false`, `cot=false`, no retrieval: the evidence sessions sorted by date string (stable), each as `### Session N:` / `Session Date:` / `Session Content:` and the
turns as `json.dumps([{"role", "content"}, ...])` (the `has_answer` flag removed), then the question date and the question. One user message, temperature 0.
Thinking is the model's default (nothing is sent to change it), as in the Margin arms.
"""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime

from margin_bench.retrieval.longmemeval import Question

from .arms import oracle_question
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


@dataclass(frozen=True)
class Reply:
    answer: str
    prompt_n: int
    predicted_n: int
    ms: int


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
    return Reply(get_str(message, "content").strip(), get_int(usage, "prompt_tokens"), get_int(usage, "completion_tokens"), ms)


def run_question(ctx: Context, question: Question, window: int, servers: Servers) -> Result:
    """The paper-oracle arm of one question: one call, one result file (same schema and resume as the other arms)."""
    key = Key(question.id, 1, window, "paper-oracle", ctx.background_jobs)
    started = datetime.now(UTC).isoformat(timespec="seconds")
    text = prompt(question)
    reply = ask(servers.chat_url, text)
    result = Result(
        schema=SCHEMA, run_id=ctx.run_id, config_hash=ctx.config_hash, run_start=started, qid=question.id, qtype=question.type, abstention=question.abstention,
        mode=1, window=window, arm="paper-oracle", repeat=key.repeat, background_jobs=ctx.background_jobs, answer=reply.answer,
        exit="done" if reply.answer else "empty_answer", cli_exit_code=0, tool_calls=[], compactions=[], compaction_failed=0, feed_events=0, padded_turns=[],
        prompt_n=reply.prompt_n, predicted_n=reply.predicted_n, request_hashes=[], ms={"feed": 0, "ask": reply.ms}, versions=dict(ctx.versions),
        feed="paper-prompt", notes=["outside Margin: the paper's dated reader prompt over the evidence sessions", f"prompt chars {len(text)}"],
    )
    ctx.store.write(key, result)
    return result
