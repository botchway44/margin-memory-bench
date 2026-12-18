"""What the judge did, in numbers: which path decided each answer, and the official and strict accuracy, overall and per question type."""

from __future__ import annotations

from collections.abc import Sequence

from .judge import Verdict


def _rate(verdicts: Sequence[Verdict], strict: bool) -> float:
    return sum(1 for v in verdicts if (v.strict if strict else v.official)) / len(verdicts) if verdicts else 0.0


def summarise(verdicts: Sequence[Verdict]) -> dict[str, object]:
    types = sorted({v.question_type for v in verdicts})
    per_type: dict[str, object] = {}
    for name in types:
        group = [v for v in verdicts if v.question_type == name]
        per_type[name] = {"n": len(group), "official": _rate(group, False), "strict": _rate(group, True),
                          "precheck": sum(1 for v in group if v.path == "precheck"), "model": sum(1 for v in group if v.path == "model")}
    return {
        "n": len(verdicts),
        "decided_by_precheck": sum(1 for v in verdicts if v.path == "precheck"),
        "decided_by_model": sum(1 for v in verdicts if v.path == "model"),
        "official_accuracy": _rate(verdicts, False),
        "strict_accuracy": _rate(verdicts, True),
        "official_strict_differ": [v.question_id for v in verdicts if v.official != v.strict],
        "precheck_vs_model_disagreements": [v.question_id for v in verdicts if v.precheck_disagrees],
        "per_type": per_type,
    }


def render_markdown(verdicts: Sequence[Verdict]) -> str:
    s = summarise(verdicts)
    lines = [
        "# Judge report", "",
        f"{s['n']} answers: {s['decided_by_precheck']} decided by the pre-check, {s['decided_by_model']} by the model.",
        f"Accuracy, official label (`'yes' in reply`): {s['official_accuracy']:.3f}; strict label (reply starts with yes): {s['strict_accuracy']:.3f}.", "",
        "| type | n | official | strict | pre-check | model |", "|---|---|---|---|---|---|",
    ]
    per_type = s["per_type"]
    if isinstance(per_type, dict):
        for name, row in per_type.items():
            if isinstance(row, dict):
                lines.append(f"| {name} | {row['n']} | {row['official']:.3f} | {row['strict']:.3f} | {row['precheck']} | {row['model']} |")
    for key, title in (("official_strict_differ", "Official and strict labels differ"), ("precheck_vs_model_disagreements", "Pre-check and model disagree (hand list)")):
        ids = s[key]
        lines += ["", f"{title}: " + (", ".join(str(i) for i in ids) if isinstance(ids, list) and ids else "none")]
    return "\n".join(lines) + "\n"
