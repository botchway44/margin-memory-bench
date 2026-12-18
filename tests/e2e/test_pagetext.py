"""The text of a notebook page that the proxy embeds (C-445 S6 (c)): what the product embeds, the person's words plus the answers, nothing else, cut at 60,000 characters
(Margin `Notebook._page_embed`). The proxy reads a page as markdown (`GET /api/notebook?what=page`), so `page_embed_text` takes the markdown apart again.
`page()` below writes the markdown the way `Notebook._write_page` does; the last test checks it against Margin's own writer and its own embed text (needs MARGIN_REPO)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from margin_bench import margin
from margin_bench.e2e.pagetext import EMBED_CHARS, page_embed_text

Entry = tuple[str, str]  # (kind, text): kind is person, thinking, answer, call, result or note


def page(number: int, entries: list[Entry]) -> str:
    heading = {"person": "## The person (2026-12-01 09:00)", "thinking": "## Thinking", "answer": "## Answer", "call": "## Tool call: web_search", "result": "## Tool result", "note": "## Note"}
    parts = [f"# Page {number}", ""]
    for kind, text in entries:
        parts += [heading[kind], text, ""]
    return "\n".join(parts)


def test_the_persons_words_and_the_answers_are_embedded_and_nothing_else():
    markdown = page(
        3,
        [("person", "what is the capital of Peru"), ("thinking", "SECRET REASONING"), ("call", '{"q": "peru"}'), ("result", "TOOL OUTPUT"), ("answer", "Lima"), ("note", "a system note")],
    )

    assert page_embed_text(markdown) == "what is the capital of Peru\nLima"


def test_several_turns_are_joined_by_a_line_break_in_page_order():
    markdown = page(1, [("person", "one"), ("answer", "two"), ("person", "three"), ("thinking", "x"), ("answer", "four")])

    assert page_embed_text(markdown) == "one\ntwo\nthree\nfour"


def test_a_page_that_opens_with_an_answer_and_an_empty_turn_are_handled():
    assert page_embed_text(page(1, [("answer", "Hello there"), ("person", ""), ("answer", "more")])) == "Hello there\nmore"


def test_a_page_with_no_words_gives_an_empty_text():
    assert page_embed_text(page(2, [("call", "{}"), ("result", "x")])) == ""
    assert page_embed_text("") == ""


def test_text_keeps_its_own_line_breaks_and_a_trailing_one():
    markdown = page(1, [("person", "line one\nline two\n"), ("answer", "end")])

    assert page_embed_text(markdown) == "line one\nline two\n\nend"


def test_the_text_is_cut_at_60000_characters():
    markdown = page(1, [("person", "p" * 59_990), ("answer", "a" * 100)])
    text = page_embed_text(markdown)

    assert EMBED_CHARS == 60_000
    assert len(text) == 60_000
    assert text == "p" * 59_990 + "\n" + "a" * 9


def test_the_marker_of_a_cut_page_read_is_not_part_of_the_text():
    markdown = page(1, [("person", "hello"), ("answer", "wor")])  # the store cut the page read here and wrote its marker
    cut = markdown[: markdown.index("wor") + 3].rstrip("\n") + "\n[... page cut at 60000 characters]"

    assert page_embed_text(cut) == "hello\nwor"


def test_thinking_and_tool_traffic_never_reach_the_cut():
    markdown = page(1, [("thinking", "t" * 70_000), ("person", "short"), ("result", "r" * 70_000), ("answer", "done")])

    assert page_embed_text(markdown) == "short\ndone"


@pytest.mark.needs_margin
def test_equal_to_marginss_own_embed_text_for_a_page_it_wrote(tmp_path: Path):
    import importlib

    margin.use_chatstore()
    notebook = importlib.import_module("chatstore.notebook")
    chatdirs = importlib.import_module("chatstore.chatdirs")
    nb = notebook.Notebook(chatdirs.ChatDirs(tmp_path / "chats", "me", tmp_path / "index"))
    calls = json.dumps([{"id": "c1", "type": "function", "function": {"name": "web_search", "arguments": '{"q": "peru"}'}}])
    messages: list[dict[str, object]] = [
        {"id": "m1", "role": "user", "content": "what is the capital of Peru\nand its size?", "timestamp": 1_700_000_000_000},
        {"id": "m2", "role": "assistant", "content": "", "reasoning": "THINKING", "toolCalls": calls, "timestamp": 1_700_000_001_000},
        {"id": "m3", "role": "tool", "content": "TOOL OUTPUT", "toolCallId": "c1", "timestamp": 1_700_000_002_000},
        {"id": "m4", "role": "assistant", "content": "Lima.\n\n## Not a heading of the page", "reasoning": "more thinking", "timestamp": 1_700_000_003_000},
        {"id": "m5", "role": "user", "content": "thanks " * 10, "timestamp": 1_700_000_004_000},
        {"id": "m6", "role": "assistant", "content": "x" * 30_000, "timestamp": 1_700_000_005_000},
        {"id": "m7", "role": "assistant", "content": "y" * 30_000, "timestamp": 1_700_000_006_000},
        {"id": "m8", "role": "assistant", "content": "z" * 30_000, "timestamp": 1_700_000_007_000},
    ]
    nb.sync("conv1", messages)
    db = sqlite3.connect(tmp_path / "index" / "notebook.sqlite")
    stored = {int(key): text for key, text in db.execute("SELECT r.key, t.text FROM part_rows r JOIN part_text t ON t.rid = r.rid WHERE r.conv = ?", ("conv1",))}
    db.close()

    assert sorted(stored) == [1, 2]
    assert stored[1] == "what is the capital of Peru\nand its size?\nLima.\n\n## Not a heading of the page"
    assert page_embed_text(nb.page("conv1", 1)) == stored[1]
    # A page whose markdown is over 60,000 characters is cut by the store's page read, headings included, so the proxy sees a little less than the product embeds
    # (the headings' own length: a known limit, see pagetext.py). Never more, never different text.
    assert len(stored[2]) == 60_000
    seen = page_embed_text(nb.page("conv1", 2))
    assert stored[2].startswith(seen)
    assert 0 < len(stored[2]) - len(seen) < 400
