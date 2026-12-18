"""How far the judge agrees with the owner's hand labels: agreement, Cohen's kappa, the confusion table per question type, and the verdict.

Confusion cells are owner x judge: `yy` both yes, `yn` owner yes and judge no, `ny` owner no and judge yes, `nn` both no.
The judge is trusted only when agreement >= 0.90, compared as whole numbers (36 of 40 passes, 35 of 40 does not). Kappa when both raters are constant (chance agreement
1) is 1.0 if they agree on every answer and 0.0 otherwise.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .handlabel import key_label, key_type

TRUST_NUMERATOR, TRUST_DENOMINATOR = 9, 10  # 0.90


@dataclass(frozen=True)
class Pair:
    question_type: str
    owner: bool
    judge: bool


@dataclass(frozen=True)
class Agreement:
    n: int
    agree: int
    agreement: float
    kappa: float
    confusion: dict[str, int]
    per_type: dict[str, dict[str, int]]
    trusted: bool

    def verdict_line(self) -> str:
        if self.trusted:
            return f"judge trusted: agreement {self.agree}/{self.n} = {self.agreement:.3f} >= 0.90, kappa {self.kappa:.3f}"
        return f"judge NOT trusted: agreement {self.agree}/{self.n} = {self.agreement:.3f} < 0.90, kappa {self.kappa:.3f}"


def _cell(pair: Pair) -> str:
    return ("y" if pair.owner else "n") + ("y" if pair.judge else "n")


def kappa(pairs: list[Pair]) -> float:
    n = len(pairs)
    if n == 0:
        return 0.0
    po = sum(1 for p in pairs if p.owner == p.judge) / n
    owner_yes, judge_yes = sum(1 for p in pairs if p.owner) / n, sum(1 for p in pairs if p.judge) / n
    pe = owner_yes * judge_yes + (1 - owner_yes) * (1 - judge_yes)
    if pe == 1:
        return 1.0 if po == 1 else 0.0
    return (po - pe) / (1 - pe)


def compare(pairs: list[Pair]) -> Agreement:
    n = len(pairs)
    agree = sum(1 for p in pairs if p.owner == p.judge)
    confusion = {"yy": 0, "yn": 0, "ny": 0, "nn": 0}
    per_type: dict[str, dict[str, int]] = defaultdict(lambda: {"yy": 0, "yn": 0, "ny": 0, "nn": 0})
    for p in pairs:
        confusion[_cell(p)] += 1
        per_type[p.question_type][_cell(p)] += 1
    trusted = n > 0 and agree * TRUST_DENOMINATOR >= n * TRUST_NUMERATOR
    return Agreement(n, agree, agree / n if n else 0.0, kappa(pairs), confusion, dict(sorted(per_type.items())), trusted)


def pairs_from(labels: dict[str, bool], key: dict[str, dict[str, object]], which: str) -> list[Pair]:
    """`which` is "official" or "strict": the judge label the owner's labels are compared with."""
    return [Pair(key_type(key[sid]), labels[sid], key_label(key[sid], which)) for sid in sorted(labels)]


def render(labels: dict[str, bool], key: dict[str, dict[str, object]]) -> str:
    lines = ["# Judge against the owner's hand labels", ""]
    for which in ("official", "strict"):
        result = compare(pairs_from(labels, key, which))
        lines += [f"## {which} label", "", result.verdict_line(), "",
                  f"Confusion (owner x judge): yes/yes {result.confusion['yy']}, owner yes judge no {result.confusion['yn']}, owner no judge yes {result.confusion['ny']}, no/no {result.confusion['nn']}", "",
                  "| type | yes/yes | owner yes, judge no | owner no, judge yes | no/no |", "|---|---|---|---|---|"]
        lines += [f"| {t} | {c['yy']} | {c['yn']} | {c['ny']} | {c['nn']} |" for t, c in result.per_type.items()]
        lines.append("")
    return "\n".join(lines)
