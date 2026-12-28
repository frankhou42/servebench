#!/usr/bin/env bash
# Rebuild everything in results/ from a clean checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync
uv run pytest -q                 # correctness first: no numbers from a broken engine
rm -rf results
uv run servebench --out results  # ~25 min on an M1 Pro
uv run servebench-plot --results results
uv run servebench-openloop --out results/openloop   # ~40 min
uv run servebench-plot --openloop results/openloop
uv run python scripts/kv_copy.py --out results/kv_copy
uv run python scripts/chunk_cost.py > results/chunk_cost.txt
