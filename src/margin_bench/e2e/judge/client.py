"""One judge call: the official settings (one user message, temperature 0, max_tokens 10) to an OpenAI-style chat server, plus a fixed seed and thinking off.

Thinking is switched off with `chat_template_kwargs: {"enable_thinking": false}` in the request body, the field llama-server reads; a thinking model would spend its
10 tokens thinking. The URL is injected (the real judge is a fresh llama-server process; the tests use a scripted one). The raw reply is returned unchanged.
Labels: the official one is `'yes' in reply.strip().lower()` (evaluate_qa.py); the strict one is a reply that STARTS with the word yes ("not yes" and "yesterday" fail).
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

from ..jsonx import ShapeError, as_dict, as_list, as_str, parse_object

SEED = 20261217
MAX_TOKENS = 10
STRICT_YES = re.compile(r"yes\b")


class JudgeError(RuntimeError):
    """The judge server failed, or answered with nothing a label can be read from."""


def official_label(reply: str) -> bool:
    return "yes" in reply.strip().lower()


def strict_label(reply: str) -> bool:
    return STRICT_YES.match(reply.strip().lower()) is not None


def request_body(prompt: str, model: str, seed: int = SEED) -> dict[str, object]:
    body: dict[str, object] = {
        "messages": [{"role": "user", "content": prompt}],
        "n": 1,
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "seed": seed,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if model:
        body["model"] = model
    return body


class ChatJudge:
    def __init__(self, url: str, model: str = "", seed: int = SEED, timeout: float = 300.0) -> None:
        base = url.rstrip("/")
        self.endpoint = base if base.endswith("/chat/completions") else f"{base}/v1/chat/completions"
        self.model, self.seed, self.timeout = model, seed, timeout

    def ask(self, prompt: str) -> str:
        data = json.dumps(request_body(prompt, self.model, self.seed)).encode()
        req = urllib.request.Request(self.endpoint, data=data, headers={"content-type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                payload = parse_object(response.read().decode("utf-8"), "judge reply")
        except (urllib.error.URLError, TimeoutError, ShapeError) as error:
            raise JudgeError(f"judge call to {self.endpoint} failed: {error}") from error
        try:
            choice = as_dict(as_list(payload.get("choices"), "choices")[0], "choice")
            content = as_str(as_dict(choice.get("message"), "message").get("content"), "content")
        except (ShapeError, IndexError) as error:
            raise JudgeError(f"judge reply has no message content: {error}") from error
        if not content.strip():
            raise JudgeError("judge reply is empty (a thinking model out of tokens?); not scored as 'no'")
        return content
