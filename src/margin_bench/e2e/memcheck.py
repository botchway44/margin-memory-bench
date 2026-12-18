"""The memory pre-flight: before any real model server starts, check that the models fit and that the machine is not already deep in swap.

The reading comes from macOS (`vm_stat`, `sysctl hw.memsize`, `sysctl vm.swapusage`) through an injectable reader, so the tests feed fixed numbers. The check refuses when
(a) the sum of the model file sizes (every shard) plus a margin is more than the free and reclaimable memory (free + inactive + speculative + purgeable pages), or
(b) swap used is above a share of swap total (default 80%). `--skip-memcheck` overrides both. It reads no model file: sizes come from `stat`.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MARGIN_GB = 4.0
DEFAULT_SWAP_PERCENT = 80
GB = 1 << 30
UNITS = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}


class MemoryRefused(RuntimeError):
    """The planned models do not fit, or the machine is already swapping heavily."""


@dataclass(frozen=True)
class Memory:
    total: int  # bytes of RAM
    reclaimable: int  # bytes free or reclaimable
    swap_used: int
    swap_total: int


Runner = Callable[[Sequence[str]], str]


def run_command(cmd: Sequence[str]) -> str:
    return subprocess.run(list(cmd), capture_output=True, text=True, check=True).stdout


def macos_reader(runner: Runner = run_command) -> Callable[[], Memory]:
    def read() -> Memory:
        stat = runner(["vm_stat"])
        size = re.search(r"page size of (\d+) bytes", stat)
        page = int(size.group(1)) if size else 16384
        pages = sum(int(m.group(1)) for name in ("free", "inactive", "speculative", "purgeable") if (m := re.search(rf"Pages {name}:\s+(\d+)\.", stat)))
        total = int(runner(["sysctl", "-n", "hw.memsize"]).strip())
        swap = runner(["sysctl", "vm.swapusage"])
        sizes = {name: float(value) * UNITS[unit] for name, value, unit in re.findall(r"(total|used) = ([\d.]+)([KMGT])", swap)}
        return Memory(total, pages * page, int(sizes.get("used", 0)), int(sizes.get("total", 0)))
    return read


def read_memory() -> Memory:
    return macos_reader()()


def size_of(models: Sequence[Path]) -> int:
    from .servers import model_files

    return sum(f.stat().st_size for model in models for f in model_files(model))


def preflight(models: Sequence[Path], reader: Callable[[], Memory] | None = None, margin_bytes: int = int(DEFAULT_MARGIN_GB * GB),
              swap_percent: int = DEFAULT_SWAP_PERCENT, skip: bool = False) -> None:
    """Raise MemoryRefused when the models plus the margin do not fit, or swap used is above `swap_percent` of swap total."""
    if skip:
        return
    mem = (reader or read_memory)()
    need = size_of(models) + margin_bytes
    if need > mem.reclaimable:
        raise MemoryRefused(f"need {need / GB:.1f} GB (models {(need - margin_bytes) / GB:.1f} + margin {margin_bytes / GB:.1f}) but only {mem.reclaimable / GB:.1f} GB is free or reclaimable; "
                            "stop other models or pass --skip-memcheck")
    if mem.swap_total and mem.swap_used * 100 > mem.swap_total * swap_percent:
        raise MemoryRefused(f"swap is {100 * mem.swap_used / mem.swap_total:.0f}% used ({mem.swap_used / GB:.1f} of {mem.swap_total / GB:.1f} GB), above {swap_percent}%; "
                            "free memory first or pass --skip-memcheck")
