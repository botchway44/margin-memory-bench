"""What the judge did, in numbers: which path decided each answer, and the official and strict accuracy, overall and per question type."""

from __future__ import annotations

from collections.abc import Sequence

from .judge import Verdict


def _rate(verdicts: Sequence[Verdict], strict: bool) -> float:
    return sum(1 for v in verdicts if (v.strict if strict else v.official)) / len(verdicts) if verdicts else 0.0


def summarise(all_verdicts: Sequence[Verdict]) -> dict[str, object]:
    verdicts = [v for v in all_verdicts if v.path == "model"]
    types = sorted({v.question_type for v in verdicts})
    per_type: dict[str, object] = {}
    for name in types:
        group = [v for v in verdicts if v.question_type == name]
        per_type[name] = {"n": len(group), "official": _rate(group, False), "strict": _rate(group, True),
                          "precheck_disagrees": sum(1 for v in group if v.precheck_disagrees)}
    return {
        "n": len(verdicts),
        "labelled_by_model": len(verdicts),
        "errors": len(all_verdicts) - len(verdicts),
        "error_ids": [v.question_id for v in all_verdicts if v.path == "error"],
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
        f"{s['n']} answers labelled by the model; {s['errors']} judge reply(ies) unusable and left out.",
        f"Accuracy, official label (`'yes' in reply`): {s['official_accuracy']:.3f}; strict label (reply starts with yes): {s['strict_accuracy']:.3f}.", "",
        "| type | n | official | strict | pre-check disagrees |", "|---|---|---|---|---|",
    ]
    per_type = s["per_type"]
    if isinstance(per_type, dict):
        for name, row in per_type.items():
            if isinstance(row, dict):
                lines.append(f"| {name} | {row['n']} | {row['official']:.3f} | {row['strict']:.3f} | {row['precheck_disagrees']} |")
    for key, title in (("official_strict_differ", "Official and strict labels differ"), ("precheck_vs_model_disagreements", "Pre-check and model disagree (hand list)"), ("error_ids", "Unusable judge replies (left out)")):
        ids = s[key]
        lines += ["", f"{title}: " + (", ".join(str(i) for i in ids) if isinstance(ids, list) and ids else "none")]
    return "\n".join(lines) + "\n"
