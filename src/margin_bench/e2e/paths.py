"""Paths the model can read. The store writes its own folder into the chat text ("Set working directory to file://<fed store>/.../work"), so the work folder's path is part of the
prompt: it must not say what the run is, and two repeats can only be byte-identical when they use the same path. `normalised_request_hashes` is the fallback for repeats in different
folders: the hash of each dumped request body after the work folder is replaced by a fixed token."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from pathlib import Path

from . import lanes
from .redact import portable

REVEALING = ("margin", "bench", "lme", "pilot", "longmemeval", "oracle", "floor", "hybrid")


def revealing_words(path: Path, active: Sequence[lanes.Lane] | None = None) -> list[str]:
    """The words of REVEALING that appear (any case) in `path` as given or once resolved, in REVEALING's order (substring match: `lme` refuses `/x/lme1`), then the words of the lanes in `active`
    (default: every registered lane; a run passes the lanes that claim its questions) that appear as a WHOLE token (`/x/a-vt-b`, not `/x/devtools`; `book` does not refuse `notebook`)."""
    text = str(path).lower() + (f"\0{path.expanduser().resolve()}".lower() if path.expanduser().is_absolute() else "")
    found = [word for word in REVEALING if word in text]
    extra = lanes.revealing() if active is None else tuple(w for lane in active for w in lane.revealing)
    return found + [w for w in dict.fromkeys(extra) if w not in found and re.search(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])", text)]


def normalised_request_hashes(dump: Path, work: Path, repo: Path | None = None) -> list[str]:
    """sha256 of every `request-*.json` of `dump` in order, with the work folder, the Margin checkout and the home folder replaced by tokens."""
    if not dump.is_dir():
        return []
    return [hashlib.sha256(portable(p.read_text(encoding="utf-8"), work, repo).encode()).hexdigest() for p in sorted(dump.glob("request-*.json"))]
