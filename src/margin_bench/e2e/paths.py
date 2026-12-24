"""Paths the model can read. The store writes its own folder into the chat text ("Set working directory to file://<fed store>/.../work"), so the work folder's path is part of the
prompt: it must not say what the run is, and two repeats can only be byte-identical when they use the same path. `normalised_request_hashes` is the fallback for repeats in different
folders: the hash of each dumped request body after the work folder is replaced by a fixed token."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .redact import portable

REVEALING = ("margin", "bench", "lme", "pilot", "longmemeval", "oracle", "floor", "hybrid", "litm", "lost", "middle", "bundle", "counterfactual", "gold", "distractor", "ruler", "vt", "variable", "hotpot", "qa2", "filler")


def revealing_words(path: Path) -> list[str]:
    """The words of REVEALING that appear (any case) in `path` as given or once resolved, in REVEALING's order."""
    text = str(path).lower() + (f"\0{path.expanduser().resolve()}".lower() if path.expanduser().is_absolute() else "")
    return [word for word in REVEALING if _occurs(word, text)]


def _occurs(word: str, text: str) -> bool:
    """Words of 3 characters or fewer (`lme`, `vt`, `qa2`) match only as a whole token (`/x/a-vt-b`, not `/x/devtools`); longer words match anywhere."""
    if len(word) > 3:
        return word in text
    return re.search(rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])", text) is not None


def normalised_request_hashes(dump: Path, work: Path, repo: Path | None = None) -> list[str]:
    """sha256 of every `request-*.json` of `dump` in order, with the work folder, the Margin checkout and the home folder replaced by tokens."""
    if not dump.is_dir():
        return []
    return [hashlib.sha256(portable(p.read_text(encoding="utf-8"), work, repo).encode()).hexdigest() for p in sorted(dump.glob("request-*.json"))]
