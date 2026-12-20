"""Tests that need a Margin checkout carry `@pytest.mark.needs_margin` and are skipped, with the reason, when MARGIN_REPO is not set.
Everything else is offline and runs on a clean clone with `uv sync` and `uv run pytest`."""

from __future__ import annotations

from pathlib import Path

import pytest

from margin_bench import margin


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if margin.available():
        return
    skip = pytest.mark.skip(reason=f"needs a Margin checkout: set {margin.REPO_ENV}=<path to a clone of botchway44/margin> (see README, 'Repeat the retrieval run')")
    for item in items:
        if "needs_margin" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def neutral_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A fresh folder whose path never names the test: pytest's `tmp_path` carries the test's name ("floor", "oracle", "hybrid"), which the run's revealing-path guard refuses."""
    return tmp_path_factory.mktemp("w")
