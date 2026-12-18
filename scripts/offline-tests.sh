#!/usr/bin/env bash
# The offline tests with no Margin checkout and no stack switches: what a clean clone runs.
set -euo pipefail
cd "$(dirname "$0")/.."
env -u MARGIN_REPO -u MARGIN_CLI -u LME_E2E_STACK uv run pytest -q "$@"
