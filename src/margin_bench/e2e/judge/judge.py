"""Judge one answer: the MODEL gives the label (the official protocol); the deterministic pre-check is kept beside it as a cross-check only.

`path` is "model" (a usable reply; `official` and `strict` are read from it after `<think>` blocks are removed) or "error" (the server answered with an error status, an empty
reply, or text with neither yes nor no: `error` says which, the labels are false and the analysis leaves the verdict out and counts it). The pre-check never decides: its
decision sits in `precheck`, and `precheck_disagrees` lists the answers where it and the model differ, for the hand list (plan, section 5).
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field

from .client import ChatJudge, JudgeUnusable, official_label, strict_label, usable
from .precheck import precheck
from .prompts import build_prompt, is_abstention


@dataclass(frozen=True)
class JudgeInput:
    question_id: str
    question_type: str
    question: str
    gold: str
    response: str


@dataclass(frozen=True)
class Verdict:
    question_id: str
    question_type: str
    abstention: bool
    path: str  # "model" | "error"
    precheck: str  # "yes" | "no" | "undecided": the cross-check, never the label
    precheck_reason: str
    reply: str  # the model's raw reply
    official: bool
    strict: bool
    error: str = ""  # why the verdict is an error; empty otherwise
    prompt_sha256: str = ""  # sha256 of the exact prompt sent
    judge_model_sha256: dict[str, str] = field(default_factory=dict)  # sha256 of every shard of the judge model, by file name

    def as_json(self) -> dict[str, object]:
        return asdict(self)

    @property
    def precheck_disagrees(self) -> bool:
        return self.path == "model" and self.precheck != "undecided" and (self.precheck == "yes") != self.official


def judge_answer(judge: ChatJudge, item: JudgeInput, model_sha256: dict[str, str] | None = None) -> Verdict:
    abstention = is_abstention(item.question_id)
    checked = precheck(item.question_type, item.gold, item.response, abstention)
    qid, qtype = item.question_id, item.question_type
    prompt = build_prompt(item.question_type, item.question, item.gold, item.response, abstention)
    sha, shas = hashlib.sha256(prompt.encode()).hexdigest(), dict(model_sha256 or {})
    try:
        reply = judge.ask(prompt)
    except JudgeUnusable as error:
        return Verdict(qid, qtype, abstention, "error", checked.decision, checked.reason, "", False, False, str(error), sha, shas)
    if not usable(reply):
        return Verdict(qid, qtype, abstention, "error", checked.decision, checked.reason, reply, False, False, "the reply has neither yes nor no", sha, shas)
    return Verdict(qid, qtype, abstention, "model", checked.decision, checked.reason, reply, official_label(reply), strict_label(reply), "", sha, shas)
