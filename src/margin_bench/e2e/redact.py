"""Command lines and paths as they are published: no machine path, no user name. `--work` becomes `$WORK`, the Margin checkout `$MARGIN_REPO`, the home folder `~`."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path


def portable(text: str, work: Path | None = None, repo: Path | None = None) -> str:
    """`text` with the work folder, the Margin checkout and the home folder replaced (the longest, most specific path first)."""
    pairs: list[tuple[str, str]] = []
    for path, name in ((work, "$WORK"), (repo, "$MARGIN_REPO"), (Path.home(), "~")):
        if path is not None:
            pairs += [(str(path), name), (str(path.resolve()), name)]
    for old, new in sorted(set(pairs), key=lambda pair: -len(pair[0])):
        text = text.replace(old, new)
    return text


def portable_argv(argv: Sequence[str], work: Path | None = None, repo: Path | None = None) -> list[str]:
    """A command line for the result file: the first word (the node binary) is only its file name, every other word goes through `portable`."""
    words = [portable(word, work, repo) for word in argv]
    if words:
        words[0] = Path(words[0]).name
    return words
