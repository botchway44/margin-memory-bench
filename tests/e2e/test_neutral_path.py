"""The work folder's path is part of what the model reads (the fed store's working-directory note), so it must be neutral, and a repeat in another folder must still compare."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from margin_bench.e2e import compare_repeats, paths

from .fakecli_helpers import drive, question, result, write_questions

ARGS = ("--mode", "1", "--window", "4096")


def test_a_work_folder_that_names_the_benchmark_is_refused(tmp_path: Path) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    with pytest.raises(SystemExit, match="margin-bench-runs"):
        drive(tmp_path, qs, *ARGS, work="margin-bench-runs/lme-pilot-a", strict_path=True)
    assert not (tmp_path / "margin-bench-runs").exists()


def test_every_revealing_word_is_caught_case_insensitively() -> None:
    for word in ("margin", "bench", "lme", "pilot", "longmemeval", "oracle", "floor", "hybrid"):
        assert paths.revealing_words(Path(f"/x/{word.upper()}/y")) == [word]
    assert paths.revealing_words(Path("/x/w/a")) == []


def test_the_override_runs_but_warns(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, *ARGS, "--allow-revealing-path", work="pilot-a") == 0
    assert "WARNING" in capsys.readouterr().out and (tmp_path / "pilot-a" / "run.json").is_file()


def test_a_neutral_work_folder_is_accepted_and_the_adapters_own_subpaths_are_neutral(tmp_path: Path) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, *ARGS, "--arm", "margin", "--arm", "floor", "--arm", "oracle", work="w/a", strict_path=True) == 0
    work = tmp_path / "w" / "a"
    names = [str(p.relative_to(work)) for sub in ("stores", "scratch", "feeds") for p in (work / sub).rglob("*") if p.name != ".margin-cli-data"]  # the marker is margin-cli's own file
    assert names
    assert not [n for n in names if paths.revealing_words(Path(n))]


def test_two_runs_in_different_folders_differ_raw_but_are_equal_once_the_work_path_is_normalised(tmp_path: Path) -> None:
    qs = write_questions(tmp_path, [question("qa")])
    assert drive(tmp_path, qs, *ARGS, work="w/a", strict_path=True) == 0 and drive(tmp_path, qs, *ARGS, work="w/b", strict_path=True) == 0
    a, b = tmp_path / "w" / "a", tmp_path / "w" / "b"
    ra, rb = result(a, "qa"), result(b, "qa")
    assert ra["request_hashes"] != rb["request_hashes"]  # the fed store's path is in the request
    assert ra["request_hashes_normalised"] == rb["request_hashes_normalised"] and ra["request_hashes_normalised"]
    got = compare_repeats.compare(a, b)
    assert (got.hashes_equal, got.hashes_equal_normalised, got.both) == (0, 1, 1)
    assert "normalised" in compare_repeats.render(got)
    assert json.dumps(ra).count(str(a)) == 0


def test_the_neutral_dir_fixture_never_names_the_test(neutral_dir: Path) -> None:
    """The gated real-stack tests use it: pytest's `tmp_path` would carry words like floor/oracle/hybrid and the run would refuse to start."""
    assert paths.revealing_words(neutral_dir / "work") == []
