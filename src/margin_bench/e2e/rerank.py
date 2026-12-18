"""Re-rank the two search replies of the store with FTS5 + dense (bge-small) by reciprocal rank fusion: the hybrid arm's retrieval (plan section 3).

Only these replies are touched, the ones the model reaches through its tools:
    notebook_search  GET /api/notebook?conv=&what=search&q=   {found: [{page, score, snippet}], episodes: [...]}      granularity: a notebook PAGE (one turn of the chat)
    search_chats     GET /api/search/messages?q=&scope=&conv=&from=&to=&limit=   {items: [{id, convId, kind, role, timestamp, snippet, score}], nextCursor, hasMore}
                     granularity: one chat MESSAGE (margin-cli never sends group=chat; that form, a `cursor` and every other route pass through unchanged)
Fusion is `margin_bench.retrieval.arms_dense.rrf_scores` (k = 60, the first 50 of each list). The dense list ranks EVERY page or message of the scope, so the fused list can hold a page the
word search missed; such a hit gets a one-line snippet cut from its text. The answer keeps the store's own shape and field names; `score` becomes the fused score (higher is
better, the order of the list is the order of the scores). Anything unexpected (a reply that is not the shape above, an empty scope) leaves the original reply untouched.
"""

from __future__ import annotations

import json
from urllib.parse import parse_qs, urlsplit

from margin_bench.retrieval.arms_dense import FUSE_DEPTH, RRF_K, rrf_scores

from .dense import DenseIndex, message_doc, page_doc
from .jsonx import ShapeError, as_dict, as_list, as_str, get_str
from .storeread import StoreReader

NOTEBOOK_TOP = 8  # how many pages `notebook_search` returns (notebook_rank.TOP in the store)
DEFAULT_LIMIT = 20  # the store's default page of message hits
SNIPPET = 160
SCORE_DIGITS = 6


def one_line(text: str, limit: int = SNIPPET) -> str:
    line = " ".join(text.split())
    return line if len(line) <= limit else line[: limit - 1] + "…"


def fuse(fts: list[str], dense: list[str], tie: list[str]) -> list[tuple[str, float]]:
    """(key, fused score) best first. A tie goes to the key that comes first in `tie`. Scores past the first 50 of the word search continue as 1/(k + rank)."""
    place = {key: i for i, key in enumerate(tie)}
    score = rrf_scores([[place[k] for k in fts], [place[k] for k in dense]], RRF_K, FUSE_DEPTH)
    fused = sorted(score, key=lambda i: (-score[i], i))
    out = [(tie[i], score[i]) for i in fused]
    seen = {key for key, _ in out}
    out += [(key, 1.0 / (RRF_K + rank)) for rank, key in enumerate(fts, start=1) if key not in seen]
    return out


def _dump(body: dict[str, object]) -> bytes:
    return json.dumps(body).encode()


class HybridRewriter:
    def __init__(self, index: DenseIndex, reader: StoreReader) -> None:
        self.index, self.reader = index, reader
        self.rewritten = 0
        self.kept = 0  # replies that matched a route but were left as the store sent them

    def wants(self, method: str, target: str) -> bool:
        parts = urlsplit(target)
        query = parse_qs(parts.query)
        if method != "GET":
            return False
        if parts.path == "/api/notebook":
            return query.get("what", [""])[0] == "search"
        return parts.path == "/api/search/messages" and query.get("group", ["message"])[0] == "message" and "cursor" not in query

    def rewrite(self, target: str, status: int, body: bytes) -> bytes | None:
        parts = urlsplit(target)
        query = parse_qs(parts.query)
        try:
            reply = as_dict(json.loads(body), "reply")
            changed = self._notebook(query, reply) if parts.path == "/api/notebook" else self._messages(query, reply)
        except (ShapeError, ValueError):
            changed = None
        if changed is None:
            self.kept += 1
            return None
        self.rewritten += 1
        return _dump(changed)

    def _notebook(self, query: dict[str, list[str]], reply: dict[str, object]) -> dict[str, object] | None:
        conv, words = query.get("conv", [""])[0], query.get("q", [""])[0]
        hits = [as_dict(h, "a page hit") for h in as_list(reply.get("found"), "found")]
        texts = self.reader.pages(conv)
        snippets: dict[str, str] = {}
        fts: list[str] = []
        for hit in hits:
            number = hit.get("page")
            if not isinstance(number, int) or isinstance(number, bool):
                raise ShapeError("a page hit has no page number")
            fts.append(f"{number:09d}")
            snippets[f"{number:09d}"] = as_str(hit.get("snippet"), "snippet")
        docs = {page_doc(conv, n, t): (f"{n:09d}", t) for n, t in sorted(texts.items())}
        if not docs and not fts:
            return None
        ranked = self.index.ranking(words, {doc: text for doc, (_, text) in docs.items()}) if docs else []
        dense = [docs[d][0] for d in ranked]
        tie = sorted({*fts, *dense})
        by_key = {key: text for key, text in docs.values()}
        items: list[dict[str, object]] = []
        for key, score in fuse(fts, dense, tie)[:NOTEBOOK_TOP]:
            snippet = snippets.get(key) or one_line(by_key.get(key, ""))
            items.append({"page": int(key), "score": round(score, SCORE_DIGITS), "snippet": snippet})
        return {**reply, "found": items}

    def _scope(self, query: dict[str, list[str]]) -> list[str]:
        chats = self.reader.conversations()
        listed = [c for raw in query.get("conv", []) for c in raw.split(",") if c]
        if "scope" in query:
            asker = next((c for c in chats if c.get("id") == query["scope"][0]), None)
            if asker is None:
                return []
            chats = [c for c in chats if c.get("workspaceId") == asker.get("workspaceId")]
        return [get_str(c, "id") for c in chats if not listed or get_str(c, "id") in listed]

    def _messages(self, query: dict[str, list[str]], reply: dict[str, object]) -> dict[str, object] | None:
        words = query.get("q", [""])[0]
        since = float(query["from"][0]) if query.get("from", [""])[0] != "" else None
        until = float(query["to"][0]) if query.get("to", [""])[0] != "" else None
        raw_limit = query.get("limit", [""])[0]
        limit = int(raw_limit) if raw_limit != "" else DEFAULT_LIMIT
        hits = [as_dict(h, "a hit") for h in as_list(reply.get("items"), "items")]
        by_key: dict[str, dict[str, object]] = {}
        fts: list[str] = []
        for hit in hits:
            key = f"{get_str(hit, 'kind')}|{get_str(hit, 'id')}"
            by_key[key] = hit
            fts.append(key)
        scope = self._scope(query)
        messages = [m for m in self.reader.messages(scope) if (since is None or m.timestamp >= since) and (until is None or m.timestamp < until)]
        if not messages and not fts:
            return None
        docs = {message_doc(m.id, m.text): m for m in messages}
        ranked = self.index.ranking(words, {doc: m.text for doc, m in docs.items()}) if docs else []
        dense = [f"message|{docs[d].id}" for d in ranked]
        made = {f"message|{m.id}": m for m in messages}
        tie = list(dict.fromkeys([*fts, *dense]))
        items: list[dict[str, object]] = []
        for key, score in fuse(fts, dense, tie)[:limit]:
            if key in by_key:
                items.append({**by_key[key], "score": round(score, SCORE_DIGITS)})
            else:
                m = made[key]
                stamp: int | float = int(m.timestamp) if m.timestamp == int(m.timestamp) else m.timestamp
                items.append({"id": m.id, "convId": m.conv, "kind": "message", "role": m.role, "timestamp": stamp, "snippet": one_line(m.text), "score": round(score, SCORE_DIGITS)})
        return {**reply, "items": items, "nextCursor": None, "hasMore": False}
