"""The pre-flight: before any real model server starts, check that the models fit in RAM and on the GPU, that swap is not already deep, and that the disk has room.

The reading comes from macOS (`vm_stat`, `sysctl hw.memsize`, `sysctl vm.swapusage`, `sysctl iogpu.wired_limit_mb`) through an injectable reader, so the tests feed fixed numbers. The check refuses when
(a) the sum of the model file sizes (every shard) plus a margin is more than the free and reclaimable memory (free + inactive + speculative + purgeable pages), or
(b) the models LOADED ON THE GPU plus a KV-cache estimate (`KV_GB_PER_1K_TOKENS` per 1K tokens of window) plus a fixed compute overhead do not fit under the Metal wired limit
    (`iogpu.wired_limit_mb`; when it is 0, macOS's default of 75% of RAM). RAM can look fine while Metal still runs out: the first pilot died of exactly that, or
(c) swap used is above a share of swap total (default 80%) AND above an absolute floor (`--max-swap-used-gb`, default 8): macOS gives swap back slowly, so a ratio alone keeps refusing after memory was freed, or
(d) the work folder's disk has less than `--min-free-disk-gb` (default 50) free.
`--skip-memcheck` skips (a) to (c); `--skip-swapcheck` skips only (c). A reading that cannot be taken (no `vm_stat`, odd output) is a clear MemoryRefused, never a traceback. It reads no model file: sizes come from `stat`.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MARGIN_GB = 4.0
DEFAULT_SWAP_PERCENT = 80
DEFAULT_MAX_SWAP_USED_GB = 8.0
DEFAULT_MIN_FREE_DISK_GB = 50.0
KV_GB_PER_1K_TOKENS = 0.1  # a conservative q8_0 KV estimate for the 35B chat model
GPU_OVERHEAD_GB = 1.0  # compute buffers
DEFAULT_WIRED_SHARE = 0.75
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
    gpu_wired_limit: int = 0  # bytes; 0 = the macOS default (75% of RAM)


Runner = Callable[[Sequence[str]], str]


def run_command(cmd: Sequence[str]) -> str:
    return subprocess.run(list(cmd), capture_output=True, text=True, check=True).stdout


def _read(runner: Runner, cmd: Sequence[str]) -> str:
    try:
        return runner(cmd)
    except (OSError, subprocess.SubprocessError) as error:
        raise MemoryRefused(f"cannot read memory: `{' '.join(cmd)}` failed ({type(error).__name__}: {error}); this pre-flight needs macOS. Pass --skip-memcheck to run without it") from error


def macos_reader(runner: Runner = run_command) -> Callable[[], Memory]:
    def read() -> Memory:
        stat = _read(runner, ["vm_stat"])
        size = re.search(r"page size of (\d+) bytes", stat)
        page = int(size.group(1)) if size else 16384
        found = [int(m.group(1)) for name in ("free", "inactive", "speculative", "purgeable") if (m := re.search(rf"Pages {name}:\s+(\d+)\.", stat))]
        if not found:
            raise MemoryRefused("cannot read memory: `vm_stat` printed no page counts; pass --skip-memcheck to run without the pre-flight")
        total_text = _read(runner, ["sysctl", "-n", "hw.memsize"]).strip()
        if not total_text.isdigit():
            raise MemoryRefused(f"cannot read memory: `sysctl -n hw.memsize` printed {total_text[:40]!r}; pass --skip-memcheck to run without the pre-flight")
        swap = _read(runner, ["sysctl", "vm.swapusage"])
        sizes = {name: float(value) * UNITS[unit] for name, value, unit in re.findall(r"(total|used) = ([\d.]+)([KMGT])", swap)}
        try:
            wired = _read(runner, ["sysctl", "-n", "iogpu.wired_limit_mb"]).strip()
        except MemoryRefused:
            wired = "0"  # the key is missing on some macOS versions: the default limit applies
        return Memory(int(total_text), sum(found) * page, int(sizes.get("used", 0)), int(sizes.get("total", 0)), int(wired) * (1 << 20) if wired.isdigit() else 0)
    return read


def read_memory() -> Memory:
    return macos_reader()()


def size_of(models: Sequence[Path]) -> int:
    from .servers import model_files

    return sum(f.stat().st_size for model in models for f in model_files(model))


def free_disk_bytes(folder: Path) -> int:
    probe = folder
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free


def preflight(models: Sequence[Path], reader: Callable[[], Memory] | None = None, margin_bytes: int = int(DEFAULT_MARGIN_GB * GB),
              swap_percent: int = DEFAULT_SWAP_PERCENT, skip: bool = False, *, skip_swap: bool = False, max_swap_used_bytes: int = int(DEFAULT_MAX_SWAP_USED_GB * GB),
              gpu_models: Sequence[Path] = (), window: int = 16384, work: Path | None = None, min_free_disk_bytes: int = 0,
              free_disk: Callable[[Path], int] = free_disk_bytes) -> None:
    """Raise MemoryRefused for the first check that fails (see the module docstring). `gpu_models` are the files loaded on the GPU in this phase (none: no GPU check)."""
    if work is not None and min_free_disk_bytes:
        free = free_disk(work)
        if free < min_free_disk_bytes:
            raise MemoryRefused(f"only {free / GB:.1f} GB of disk is free where {work} is, below --min-free-disk-gb ({min_free_disk_bytes / GB:.0f} GB)")
    skip_swap = skip_swap or skip  # --skip-memcheck still skips everything memory-related, as before
    if skip and skip_swap:
        return
    mem = (reader or read_memory)()
    if not skip:
        need = size_of(models) + margin_bytes
        if need > mem.reclaimable:
            raise MemoryRefused(f"need {need / GB:.1f} GB (models {(need - margin_bytes) / GB:.1f} + margin {margin_bytes / GB:.1f}) but only {mem.reclaimable / GB:.1f} GB is free or reclaimable; "
                                "stop other models or pass --skip-memcheck")
        if gpu_models:
            limit = mem.gpu_wired_limit or int(mem.total * DEFAULT_WIRED_SHARE)
            gpu = size_of(gpu_models) + int((KV_GB_PER_1K_TOKENS * window / 1024 + GPU_OVERHEAD_GB) * GB)
            if gpu > limit:
                raise MemoryRefused(f"the GPU needs about {gpu / GB:.1f} GB (models {size_of(gpu_models) / GB:.1f} + KV and buffers) but the Metal wired limit is {limit / GB:.1f} GB "
                                    f"({'iogpu.wired_limit_mb' if mem.gpu_wired_limit else '75% of RAM'}); run the phases one model at a time (--summary-ngl 0), raise the limit with sysctl, or pass --skip-memcheck")
    if not skip_swap and mem.swap_total and mem.swap_used * 100 > mem.swap_total * swap_percent and mem.swap_used > max_swap_used_bytes:
        raise MemoryRefused(f"swap is {100 * mem.swap_used / mem.swap_total:.0f}% used ({mem.swap_used / GB:.1f} of {mem.swap_total / GB:.1f} GB), above {swap_percent}% and above "
                            f"{max_swap_used_bytes / GB:.0f} GB; free memory first, raise --max-swap-used-gb, or pass --skip-swapcheck")
