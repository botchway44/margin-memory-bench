"""The memory pre-flight and the real server command lines (offline: the readings are injected, no model file is read)."""

from __future__ import annotations

from pathlib import Path

import pytest

from margin_bench.e2e import memcheck, run, servers
from margin_bench.e2e.testing import TINY

GB = 1 << 30
VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               100000.
Pages active:                             500000.
Pages inactive:                           200000.
Pages speculative:                         10000.
Pages purgeable:                           20000.
"""


def test_the_summary_server_can_run_on_cpu_and_has_no_host_cache() -> None:
    default = servers.real_summary_argv(Path("/m/g.gguf"), 53002)
    cpu = servers.real_summary_argv(Path("/m/g.gguf"), 53002, ngl=0)
    assert default[default.index("-ngl") + 1] == "99" and cpu[cpu.index("-ngl") + 1] == "0"
    assert cpu[cpu.index("--cache-ram") + 1] == "0"
    assert "--jinja" in servers.real_chat_argv(Path("/m/q.gguf"), 53001, 16384)


def test_summary_ngl_is_a_run_flag(tmp_path: Path) -> None:
    assert run.parse_args(["--work", str(tmp_path), "--questions", str(TINY), "--mode", "1", "--window", "4096", "--cli", "x", "--summary-ngl", "0"]).summary_ngl == 0
    assert run.parse_args(["--work", str(tmp_path), "--questions", str(TINY), "--mode", "1", "--window", "4096", "--cli", "x"]).summary_ngl == 99


def test_vm_stat_sysctl_parsing() -> None:
    reader = memcheck.macos_reader(lambda cmd: {"vm_stat": VM_STAT, "hw.memsize": "51539607552\n", "vm.swapusage": "vm.swapusage: total = 2048.00M  used = 1024.00M  free = 1024.00M  (encrypted)\n"}[cmd[-1] if cmd[0] == "sysctl" else cmd[0]])
    got = reader()
    assert got.total == 51539607552 and got.swap_total == 2048 * 1024 * 1024 and got.swap_used == 1024 * 1024 * 1024
    assert got.reclaimable == (100000 + 200000 + 10000 + 20000) * 16384


def mem(free_gb: float, swap_used_gb: float = 0, swap_total_gb: float = 10) -> memcheck.Memory:
    return memcheck.Memory(total=48 * GB, reclaimable=int(free_gb * GB), swap_used=int(swap_used_gb * GB), swap_total=int(swap_total_gb * GB))


def model(tmp_path: Path, gb_in_bytes: int) -> Path:
    path = tmp_path / "m.gguf"
    path.write_bytes(b"x" * gb_in_bytes)
    return path


def test_models_that_fit_pass(tmp_path: Path) -> None:
    memcheck.preflight([model(tmp_path, 1000)], reader=lambda: mem(20), margin_bytes=1000)


def test_models_that_do_not_fit_are_refused_with_the_numbers(tmp_path: Path) -> None:
    with pytest.raises(memcheck.MemoryRefused, match=r"need .* free .* --skip-memcheck"):
        memcheck.preflight([model(tmp_path, 5000)], reader=lambda: memcheck.Memory(48 * GB, 3000, 0, 0), margin_bytes=1000)


def test_heavy_swap_is_refused_even_when_the_models_fit(tmp_path: Path) -> None:
    with pytest.raises(memcheck.MemoryRefused, match="swap"):
        memcheck.preflight([model(tmp_path, 1000)], reader=lambda: mem(40, swap_used_gb=9, swap_total_gb=10), margin_bytes=1000)
    memcheck.preflight([model(tmp_path, 1000)], reader=lambda: mem(40, swap_used_gb=7, swap_total_gb=10), margin_bytes=1000)  # 70%: under the 80% default


def test_skip_overrides(tmp_path: Path) -> None:
    memcheck.preflight([model(tmp_path, 5000)], reader=lambda: memcheck.Memory(48 * GB, 1, 9 * GB, 10 * GB), margin_bytes=1000, skip=True)


def test_all_shards_of_a_sharded_model_count(tmp_path: Path) -> None:
    for n in (1, 2, 3):
        (tmp_path / f"Q-0000{n}-of-00003.gguf").write_bytes(b"x" * 100)
    assert [p.name for p in servers.model_files(tmp_path / "Q-00001-of-00003.gguf")] == [f"Q-0000{n}-of-00003.gguf" for n in (1, 2, 3)]
    with pytest.raises(memcheck.MemoryRefused):
        memcheck.preflight([tmp_path / "Q-00001-of-00003.gguf"], reader=lambda: memcheck.Memory(48 * GB, 250, 0, 0), margin_bytes=0)


def test_a_real_run_is_refused_before_any_server_starts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    chat, summary = model(tmp_path, 100), tmp_path / "s.gguf"
    summary.write_bytes(b"x" * 100)
    monkeypatch.setattr(memcheck, "read_memory", lambda: memcheck.Memory(48 * GB, 10, 0, 0))
    with pytest.raises(SystemExit, match="memory"):
        run.main(["--cli", "x", "--work", str(tmp_path / "w"), "--questions", str(TINY), "--ids", "q1", "--mode", "1", "--window", "4096", "--servers", "real", "--qwen", str(chat),
                  "--summary-model", str(summary), "--memory-margin-gb", "0"])
