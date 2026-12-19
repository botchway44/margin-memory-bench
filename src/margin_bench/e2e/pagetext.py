"""The text of a notebook page that is embedded: the person's words plus the answers, cut at 60,000 characters (C-445; Margin `Notebook._page_embed`, `EMBED_CHARS`).

The product builds it from the page's log entries: every user and assistant entry that has text, in order, joined by a line break, cut at 60,000 characters; thinking, tool calls,
tool results and notes are left out. The proxy cannot read the log, only the page as markdown (`GET /api/notebook?conv=&what=page&page=`), which `Notebook._write_page` writes as

    # Page N
    <blank>
    ## The person (YYYY-MM-DD HH:MM) | ## Thinking | ## Answer | ## Tool call: <name> | ## Tool result | ## Note
    <the entry's text>
    <blank>

so `page_embed_text` takes it apart again at those headings and keeps the sections "The person" and "Answer". Two limits, both rare and both kept on purpose rather than hidden:
a line of the person's or the assistant's own text that is exactly one of those headings, after a blank line, would split that text there; and the page read itself is cut at 60,000 characters of markdown
(headings, thinking and tool traffic included), so on a page longer than that the proxy sees a little less than the product embeds (never different text). Standard library only.
"""

from __future__ import annotations

import re

EMBED_CHARS = 60_000  # Margin `notebook.EMBED_CHARS` (= PAGE_CHARS)
CUT_MARKER = re.compile(r"\n\[\.\.\. page cut at \d+ characters\]\Z")
HEADING = re.compile(r"^## (The person \(\d{4}-\d{2}-\d{2} \d{2}:\d{2}\)|Thinking|Answer|Tool call: [^\n]*|Tool result|Note)$", re.MULTILINE)
EMBEDDED = ("The person", "Answer")


def page_embed_text(markdown: str) -> str:
    cut = CUT_MARKER.search(markdown)
    body = markdown[: cut.start()] if cut else markdown
    found = list(HEADING.finditer(body))
    texts: list[str] = []
    for position, heading in enumerate(found):
        last = position + 1 == len(found)
        end = len(body) if last else found[position + 1].start()
        text = body[heading.end() + 1 : end]  # after the heading line's own line break
        if not last:
            text = text.removesuffix("\n\n")  # the blank line before the next heading (an entry's text is followed by "" in the writer's list)
        elif cut is None:
            text = text.removesuffix("\n")
        if text and heading.group(1).startswith(EMBEDDED):
            texts.append(text)
    return "\n".join(texts)[:EMBED_CHARS]
