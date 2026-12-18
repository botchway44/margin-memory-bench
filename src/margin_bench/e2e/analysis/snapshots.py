"""Arms that share one fed store must have asked byte-for-byte (content-for-content) equal copies of it: flag the questions where they did not."""

from __future__ import annotations

from ..jsonx import get_str
from .outcomes import Outcomes


def mismatches(outcomes: Outcomes) -> list[str]:
    """One line per (question, mode, window) where results with the same `fed_store_sha256` carry different `snapshot_sha256` values. Results without both hashes are skipped."""
    seen: dict[tuple[str, int, int, str], dict[str, str]] = {}
    for (arm, mode, window), by_qid in outcomes.cells.items():
        for qid, outcome in by_qid.items():
            fed, snap = get_str(outcome.result, "fed_store_sha256"), get_str(outcome.result, "snapshot_sha256")
            if fed and snap:
                seen.setdefault((qid, mode, window, fed), {})[arm] = snap
    return [f"WARNING: `{qid}` mode {mode} {window // 1024}K: arms of one feed asked different copies of it (snapshot hashes: "
            + ", ".join(f"{arm} {snap[:12]}" for arm, snap in sorted(by_arm.items())) + "). Their answers may differ because of the store, not the retrieval."
            for (qid, mode, window, _fed), by_arm in sorted(seen.items()) if len(set(by_arm.values())) > 1]
