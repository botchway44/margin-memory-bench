"""The official judge prompts of LongMemEval (https://github.com/xiaowu0162/LongMemEval, MIT, (c) 2024 Di Wu), vendored byte for byte.

Source:  https://raw.githubusercontent.com/xiaowu0162/LongMemEval/9e0b455f/src/evaluation/evaluate_qa.py
Commit:  9e0b455f
SHA-256: ecce9c4c79dc89d99534ac17b383a5cbb5b9f0c69ee98adaf0684742e3d95251 (of the whole file, kept beside this module as official_evaluate_qa.py.txt)

The templates are not retyped: they are read out of that file with `ast`, so what is sent is what the official script sends. `load_templates` refuses a
file whose hash differs from SHA256. The five templates, in the file's order: the base one (single-session-user, single-session-assistant, multi-session),
temporal-reasoning, knowledge-update, single-session-preference, and abstention (any question whose id contains "_abs", whatever its type).
"""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path

SOURCE_URL = "https://raw.githubusercontent.com/xiaowu0162/LongMemEval/9e0b455f/src/evaluation/evaluate_qa.py"
COMMIT = "9e0b455f"
SHA256 = "ecce9c4c79dc89d99534ac17b383a5cbb5b9f0c69ee98adaf0684742e3d95251"
VENDORED = Path(__file__).resolve().parent / "official_evaluate_qa.py.txt"

BASE_TYPES = ("single-session-user", "single-session-assistant", "multi-session")
ALL_TYPES = (*BASE_TYPES, "temporal-reasoning", "knowledge-update", "single-session-preference")
KEYS = ("base", "temporal-reasoning", "knowledge-update", "single-session-preference", "abstention")


class VendorError(ValueError):
    """The vendored file is not the official one, or its shape changed."""


def is_abstention(question_id: str) -> bool:
    """The official script: `'_abs' in entry['question_id']`."""
    return "_abs" in question_id


def _parse(source: str) -> ast.Module:
    return ast.parse(source)


def _function(tree: ast.Module) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "get_anscheck_prompt":
            return node
    raise VendorError("get_anscheck_prompt not found in the vendored file")


def official_source() -> str:
    """The text of `get_anscheck_prompt` as the official file has it (tests run it to compare)."""
    text = vendored_text()
    segment = ast.get_source_segment(text, _function(_parse(text)))
    if segment is None:
        raise VendorError("cannot cut get_anscheck_prompt out of the vendored file")
    return segment


def vendored_text() -> str:
    data = VENDORED.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise VendorError(f"{VENDORED.name} has sha256 {digest}, expected {SHA256}")
    return data.decode("utf-8")


def load_templates() -> dict[str, str]:
    text = vendored_text()
    found: list[tuple[int, str]] = []
    for node in ast.walk(_function(_parse(text))):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
            if isinstance(target, ast.Name) and target.id == "template" and isinstance(value, ast.Constant) and isinstance(value.value, str):
                found.append((node.lineno, value.value))
    found.sort()
    if len(found) != len(KEYS):
        raise VendorError(f"expected {len(KEYS)} templates, found {len(found)}")
    return {key: template for key, (_line, template) in zip(KEYS, found)}


def build_prompt(question_type: str, question: str, gold: str, response: str, abstention: bool) -> str:
    """The official prompt: `template.format(question, answer, response)` (`gold` is the rubric for single-session-preference, the explanation for an abstention)."""
    templates = load_templates()
    if abstention:
        template = templates["abstention"]
    elif question_type in BASE_TYPES:
        template = templates["base"]
    elif question_type in KEYS:
        template = templates[question_type]
    else:
        raise ValueError(f"no official judge prompt for question type {question_type!r}")
    return template.format(question, gold, response)
