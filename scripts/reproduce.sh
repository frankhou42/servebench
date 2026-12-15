#!/usr/bin/env bash
# Rebuild everything in results/ from a clean checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync
uv run pytest -q                 # correctness first: no numbers from a broken engine
rm -rf results
uv run servebench --out results  # ~25 min on an M1 Pro
uv run servebench-plot --results results
