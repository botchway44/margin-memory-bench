"""Reads the throwaway store's own texts over its HTTP API, the way margin-cli does (the read channel: header `x-margin-access: read`): the chats, a chat's notebook
pages and its messages. The hybrid arm embeds exactly these texts (a page: what the product embeds, see pagetext.py). Standard library only; refuses the owner's live ports."""

from __future__ import annotations

import http.client
import json
import re
from dataclasses import dataclass
from urllib.parse import urlencode

from .jsonx import ShapeError, as_dict, as_list, get_str
from .pagetext import page_embed_text
from .procs import refuse_live_port

PAGE_LINE = re.compile(r"^(\d+) \|", re.MULTILINE)
QUERY_CHUNK = 200


class StoreReadError(RuntimeError):
    pass


@dataclass(frozen=True)
class Message:
    id: str
    conv: str
    role: str
    timestamp: float
    text: str


def readable(row: dict[str, object]) -> bool:
    """What fts.py indexes of a message: a user or assistant turn with text, not synthetic (a message the person could read)."""
    content = row.get("content")
    return row.get("role") in ("user", "assistant") and isinstance(content, str) and content.strip() != "" and not row.get("isSynthetic")


class StoreReader:
    def __init__(self, port: int, timeout: float = 120.0) -> None:
        refuse_live_port(port, "store reader")
        self.port, self.timeout = port, timeout

    def _call(self, method: str, path: str, body: object = None) -> object:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        headers = {"x-margin-access": "read"}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["content-type"] = "application/json"
        try:
            connection.request(method, path, body=data, headers=headers)
            reply = connection.getresponse()
            raw = reply.read()
            status = reply.status
        except OSError as error:
            raise StoreReadError(f"{method} {path}: {error}") from error
        finally:
            connection.close()
        if status != 200:
            raise StoreReadError(f"{method} {path} answered {status}")
        loaded: object = json.loads(raw)
        return loaded

    def conversations(self) -> list[dict[str, object]]:
        return [as_dict(row, "a conversation") for row in as_list(self._call("GET", "/api/conversations"), "conversations")]

    def pages(self, conv: str) -> dict[int, str]:
        """The notebook pages of a chat that hold words: {page number: the text the product embeds} (the person's words plus the answers, cut at 60,000 characters:
        `pagetext.page_embed_text`; a private page, or one with only tool traffic, has none and is left out)."""
        index = get_str(as_dict(self._call("GET", "/api/notebook?" + urlencode({"conv": conv, "what": "index"})), "index reply"), "index")
        found: dict[int, str] = {}
        for number in sorted({int(n) for n in PAGE_LINE.findall(index)}):
            try:
                reply = as_dict(self._call("GET", "/api/notebook?" + urlencode({"conv": conv, "what": "page", "page": str(number)})), "page reply")
            except StoreReadError:
                continue  # the page vanished between the index and the read
            text = page_embed_text(get_str(reply, "page"))
            if text.strip():
                found[number] = text
        return found

    def messages(self, convs: list[str]) -> list[Message]:
        out: list[Message] = []
        for start in range(0, len(convs), QUERY_CHUNK):
            rows = self._call("POST", "/api/messages/query", {"field": "convId", "op": "in", "value": convs[start : start + QUERY_CHUNK]})
            for item in as_list(rows, "messages"):
                row = as_dict(item, "a message")
                stamp = row.get("timestamp")
                if readable(row):
                    if not isinstance(stamp, (int, float)) or isinstance(stamp, bool):
                        raise ShapeError("a message has no timestamp")
                    out.append(Message(get_str(row, "id"), get_str(row, "convId"), get_str(row, "role"), float(stamp), get_str(row, "content")))
        return sorted(out, key=lambda m: (m.conv, m.timestamp, m.id))
