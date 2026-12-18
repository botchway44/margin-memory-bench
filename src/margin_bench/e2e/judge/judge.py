"""Judge one answer: the pre-check first, the model when the pre-check is undecided. Every Verdict records which path decided.

`path` is "precheck" (decided without a model) or "model". With `audit_precheck=True` the model is asked as well when the pre-check decided, and its reply is kept in
`audit_reply` so a disagreement can go on the hand list (the plan, section 5); the pre-check still decides the label.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .client import ChatJudge, official_label, strict_label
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
    path: str  # "precheck" | "model"
    precheck: str  # "yes" | "no" | "undecided"
    precheck_reason: str
    reply: str  # the model's raw reply; empty when the pre-check decided
    official: bool
    strict: bool
    audit_reply: str  # the model's raw reply on a pre-checked answer (audit mode); else empty

    def as_json(self) -> dict[str, object]:
        return asdict(self)

    @property
    def precheck_disagrees(self) -> bool:
        return self.path == "precheck" and bool(self.audit_reply) and official_label(self.audit_reply) != self.official


def ask_model(judge: ChatJudge, item: JudgeInput) -> str:
    prompt = build_prompt(item.question_type, item.question, item.gold, item.response, is_abstention(item.question_id))
    return judge.ask(prompt)


def judge_answer(judge: ChatJudge, item: JudgeInput, audit_precheck: bool = False) -> Verdict:
    abstention = is_abstention(item.question_id)
    checked = precheck(item.question_type, item.gold, item.response, abstention)
    qid, qtype, decision, why = item.question_id, item.question_type, checked.decision, checked.reason
    if decision != "undecided":
        label = decision == "yes"
        audit = ask_model(judge, item) if audit_precheck else ""
        return Verdict(qid, qtype, abstention, "precheck", decision, why, "", label, label, audit)
    reply = ask_model(judge, item)
    return Verdict(qid, qtype, abstention, "model", decision, why, reply, official_label(reply), strict_label(reply), "")
