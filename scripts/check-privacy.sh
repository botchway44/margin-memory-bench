#!/usr/bin/env bash
# Fails when a tracked or staged file holds a machine path or a personal identifier. Run before every commit: scripts/check-privacy.sh
set -euo pipefail
cd "$(dirname "$0")/.."
pattern='/Users/|/home/[a-z]|emmanuel|botwe|asamoah|@gmail\.com|sk-[A-Za-z0-9]{20}|ghp_[A-Za-z0-9]{20}'
if grep -rIEn --exclude-dir=.git --exclude-dir=.venv --exclude-dir=__pycache__ --exclude=uv.lock --exclude=check-privacy.sh "$pattern" . ; then
  echo "check-privacy: remove the matches above" >&2
  exit 1
fi
echo "check-privacy: clean"
