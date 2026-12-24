"""What a run records about its inputs, in `run.json` and in every result file's `versions`: the sha256 of EVERY model shard, which `llama-server` ran (its resolved
path and `--version` text), the sha256 of the dataset file, and where LongMemEval comes from (the commit the judge prompts were vendored at)."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

from .judge.prompts import COMMIT as LME_COMMIT
from .judge.prompts import SOURCE_URL
from .redact import portable
from .servers import model_files, sha256_cached

LME_SOURCE = f"github.com/xiaowu0162/LongMemEval@{LME_COMMIT} ({SOURCE_URL})"
Runner = Callable[[Sequence[str]], str]


def run_version(cmd: Sequence[str]) -> str:
    done = subprocess.run(list(cmd), capture_output=True, text=True, check=False, timeout=60)
    return (done.stdout + done.stderr).strip()


def model_shas(model: Path, cache: Path) -> dict[str, str]:
    """file name -> sha256 for every shard of the model (`X-00001-of-00003.gguf` gives three entries)."""
    return {f.name: sha256_cached(f, cache) for f in model_files(model)}


def llama_server_info(runner: Runner = run_version, which: Callable[[str], str | None] = shutil.which) -> dict[str, str]:
    """The `llama-server` first on the PATH: its resolved path and what `--version` prints ('not found' when there is none)."""
    found = which("llama-server")
    if found is None:
        return {"path": "not found", "version": "not found"}
    return {"path": portable(str(Path(found).resolve())), "version": runner([found, "--version"])}


LITM_SOURCE = "github.com/nelson-liu/lost-in-the-middle (NaturalQuestions 20-document files, CC BY-SA 4.0), converted by margin_bench.longctx.convert_litm, counterfactual variant"


LITM_ORIGINAL_SOURCE = "github.com/nelson-liu/lost-in-the-middle (NaturalQuestions 20-document files, CC BY-SA 4.0), original data and answers unchanged, converted by margin_bench.longctx.convert_litm"


def dataset_source(path: Path) -> str:
    """Where the questions come from: a file written by `convert_litm` has a `side.json` beside it that says so; any other file is LongMemEval."""
    side = path.parent / "side.json"
    if side.is_file():
        try:
            data = json.loads(side.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return LME_SOURCE
        settings = data.get("settings") if isinstance(data, dict) else None
        if isinstance(settings, dict) and settings.get("variant") == "original":
            return LITM_ORIGINAL_SOURCE
        if isinstance(settings, dict) and settings.get("variant") == "counterfactual":
            return LITM_SOURCE
    return LME_SOURCE


def dataset_info(path: Path, cache: Path) -> dict[str, str]:
    return {"file": path.name, "sha256": sha256_cached(path, cache), "source": dataset_source(path)}


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()
