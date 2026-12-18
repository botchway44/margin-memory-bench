"""The judge prompts are the official ones, byte for byte (C-434, slice S2). The expected hash below was computed from the file fetched from GitHub at commit 9e0b455f."""

from __future__ import annotations

import hashlib

import pytest

from margin_bench.e2e.judge import prompts

OFFICIAL_SHA256 = "ecce9c4c79dc89d99534ac17b383a5cbb5b9f0c69ee98adaf0684742e3d95251"
TYPES = [*prompts.ALL_TYPES]


def test_vendored_file_is_the_official_bytes() -> None:
    assert hashlib.sha256(prompts.VENDORED.read_bytes()).hexdigest() == OFFICIAL_SHA256
    assert prompts.SHA256 == OFFICIAL_SHA256
    assert prompts.COMMIT == "9e0b455f" and "9e0b455f" in prompts.SOURCE_URL


def test_five_templates_with_the_known_wording() -> None:
    templates = prompts.load_templates()
    assert list(templates) == list(prompts.KEYS)
    assert all(t.count("{}") == 3 for t in templates.values())
    assert "do not penalize off-by-one errors" in templates["temporal-reasoning"]
    assert "some previous information along with an updated answer" in templates["knowledge-update"]
    assert "The model does not need to reflect all the points" in templates["single-session-preference"]
    assert "unanswerable question" in templates["abstention"]
    assert "off-by-one" not in templates["base"] and "off-by-one" not in templates["knowledge-update"]


@pytest.mark.parametrize("abstention", [False, True])
@pytest.mark.parametrize("qtype", TYPES)
def test_prompt_equals_what_the_official_function_builds(qtype: str, abstention: bool) -> None:
    namespace: dict[str, object] = {}
    exec(prompts.official_source(), namespace)  # noqa: S102 - the official function itself, cut out of the pinned file
    official = namespace["get_anscheck_prompt"]
    assert callable(official)
    expected = official(qtype, "Q? {x}", "gold {}", "resp\nline", abstention=abstention)
    assert prompts.build_prompt(qtype, "Q? {x}", "gold {}", "resp\nline", abstention) == expected


def test_unknown_type_is_refused() -> None:
    with pytest.raises(ValueError):
        prompts.build_prompt("made-up", "q", "a", "r", False)


def test_a_changed_byte_is_refused(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    changed = tmp_path / "official.txt"
    changed.write_bytes(prompts.VENDORED.read_bytes().replace(b"Answer yes or no only", b"Answer yes or no onl"))
    monkeypatch.setattr(prompts, "VENDORED", changed)
    with pytest.raises(prompts.VendorError):
        prompts.load_templates()
