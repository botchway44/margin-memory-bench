"""One result file per (background-jobs, mode, window, arm, question, repeat), written atomically; a restart skips the files that exist.

Path: `<work>/results/bg-<on|off>/mode<M>/<W>/<arm>/<qid>.r<k>.json`. `<work>/run.json` holds the hash of the run-level settings (not of what was
selected: modes, windows, arms and questions may grow between runs); a resume under a different hash is refused (plan section 4).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .jsonx import as_dict, parse_object

SCHEMA = 1


class ConfigMismatch(RuntimeError):
    """The work folder was started under other settings."""


@dataclass(frozen=True)
class Key:
    qid: str
    mode: int
    window: int
    arm: str
    background_jobs: bool
    repeat: int = 1

    def relative(self) -> Path:
        bg = "on" if self.background_jobs else "off"
        return Path("results") / f"bg-{bg}" / f"mode{self.mode}" / str(self.window) / self.arm / f"{self.qid}.r{self.repeat}.json"


@dataclass
class Result:
    """The result line of plan section 4 that S1 can fill; later slices add `judge` fields beside it, never inside."""

    schema: int
    run_id: str
    config_hash: str
    run_start: str
    qid: str
    qtype: str
    abstention: bool
    mode: int
    window: int
    arm: str
    repeat: int
    background_jobs: bool
    answer: str
    exit: str
    cli_exit_code: int
    tool_calls: list[dict[str, object]]
    compactions: list[dict[str, object]]
    compaction_failed: int
    feed_events: int
    padded_turns: list[str]
    prompt_n: int
    predicted_n: int
    request_hashes: list[str]
    ms: dict[str, int]
    versions: dict[str, object]
    commands: list[list[str]] = field(default_factory=list)  # every margin-cli command line of this question (node path first), for audit
    feed: str = "ingest"
    notes: list[str] = field(default_factory=list)
    # S3b, measured from the request dumps (evidence.py has the exact definitions); null = not measured, and the value of every older result file
    evidence_live_at_question: bool | None = None
    evidence_tool: str | None = None
    feed_background_jobs: bool = False  # the store's background jobs ran during the FEED (the ask always runs with them off, so `background_jobs` is False in every ask result)
    settings_ignored: list[dict[str, object]] = field(default_factory=list)  # the CLI's `setting_ignored` events: they show whether temperature and seed were applied
    feed_names: dict[str, str] = field(default_factory=dict)  # neutral tag, chat and project names the model saw (they carry no question id and no arm name)
    snapshot_sha256: str = ""  # hash of the copy of the fed store this arm asked (two arms of one feed show the same hash)
    fed_store_sha256: str = ""  # hash of the fed folder itself, after the feed
    request_hashes_normalised: list[str] = field(default_factory=list)  # the same bodies hashed with the work folder replaced by $WORK: equal across repeats in different folders
    finish_reason: str = ""  # single-call arms: why the server stopped (`stop`, or `length` = the answer limit was reached, often inside the thinking); "" for the Margin arms and older files (not written when empty)
    reasoning_tokens: int = 0  # single-call arms: thinking tokens (from the server's usage when it reports them, else estimated from `reasoning_content` at 3.5 characters a token); not written when 0
    ended_early: bool = False  # run_end exit was turn_limit, loop or stalled: a model outcome, scored by the judge as printed (usually wrong), never retried or dropped
    answer_final: bool | None = None  # the `final` field of the CLI's answer event (true: a real final answer, false: the last text before a stop); None when the CLI does not send it
    retries: list[str] = field(default_factory=list)  # one line per failed attempt that came before this (successful) one: the question is retried once


def config_hash(config: dict[str, object]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def atomic_write(path: Path, text: str) -> None:
    """Temp file in the same folder, then rename: a killed run leaves either no file or a whole one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


LANE_FIELDS = {"finish_reason": "", "reasoning_tokens": 0}  # fields only single-call arms fill: left out of the file while they hold their default, so a LongMemEval result file keeps the bytes it always had


def _record(result: Result) -> dict[str, object]:
    row = asdict(result)
    for name, default in LANE_FIELDS.items():
        if row.get(name) == default:
            del row[name]
    return row


class ResultStore:
    def __init__(self, work: Path) -> None:
        self.work = work

    def check_config(self, config: dict[str, object]) -> str:
        """Record the run-level settings on first use; refuse a later run whose settings hash differs. Returns the hash."""
        digest = config_hash(config)
        path = self.work / "run.json"
        if path.is_file():
            saved = parse_object(path.read_text(encoding="utf-8"), str(path))
            if saved.get("config_hash") != digest:
                old = saved.get("config")
                old = old if isinstance(old, dict) else {}
                differing = sorted(k for k in set(old) | set(config) if old.get(k) != config.get(k))
                raise ConfigMismatch(f"{path} was written under another configuration ({saved.get('config_hash')} != {digest}); differing settings: {', '.join(differing) or 'unknown'}; use a new --work folder")
        else:
            atomic_write(path, json.dumps({"config_hash": digest, "config": config}, indent=1, sort_keys=True))
        return digest

    def update_run(self, where: list[str], value: object) -> None:
        """Set `run.json[where[0]][where[1]]... = value` (the run-level notes the sampler writes: memory per window), atomically; the config hash is untouched."""
        path = self.work / "run.json"
        document: dict[str, object] = parse_object(path.read_text(encoding="utf-8"), str(path)) if path.is_file() else {}
        node = document
        for name in where[:-1]:
            child = node.get(name)
            if not isinstance(child, dict):
                child = {}
                node[name] = child
            node = child
        node[where[-1]] = value
        atomic_write(path, json.dumps(document, indent=1, sort_keys=True))

    def path(self, key: Key) -> Path:
        return self.work / key.relative()

    def done(self, key: Key) -> bool:
        return self.path(key).is_file()

    def failed_path(self, key: Key) -> Path:
        return self.work / "failed" / key.relative().relative_to("results")

    def dropped(self, key: Key) -> bool:
        """The question failed on every attempt (a record in `failed/`, no result file). A resume skips it; `--retry-failed` runs it again."""
        return self.failed_path(key).is_file() and not self.done(key)

    def write_failed(self, key: Key, record: dict[str, object]) -> Path:
        path = self.failed_path(key)
        atomic_write(path, json.dumps(record, indent=1, ensure_ascii=False) + "\n")
        return path

    def clear_failed(self, key: Key) -> None:
        self.failed_path(key).unlink(missing_ok=True)

    def failed_records(self) -> list[tuple[Path, dict[str, object]]]:
        base = self.work / "failed"
        return [(p.relative_to(base), as_dict(json.loads(p.read_text(encoding="utf-8")), str(p))) for p in sorted(base.rglob("*.json"))] if base.is_dir() else []

    def write(self, key: Key, result: Result) -> Path:
        path = self.path(key)
        atomic_write(path, json.dumps(_record(result), indent=1, ensure_ascii=False) + "\n")
        self.clear_failed(key)
        return path

    def read(self, key: Key) -> dict[str, object]:
        return as_dict(json.loads(self.path(key).read_text(encoding="utf-8")), str(self.path(key)))
