#!/usr/bin/env bash
# Every measurement on an NVIDIA GPU, in its own folder: results/cuda-<gpu>/.
# uv.lock pins the CPU build of torch on Linux (for CI), so this swaps in the
# CUDA build of the same version and then runs without syncing.
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync
uv pip install --reinstall-package torch "torch==2.9.1" --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
run() { uv run --no-sync "$@"; }
run python -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU visible'"
gpu=$(run python -c "import re, torch; print(re.sub(r'[^a-z0-9]+', '-', torch.cuda.get_device_name().lower()).strip('-'))")
out="results/cuda-$gpu"
run pytest -q
run python scripts/kv_copy.py --device cuda --out "$out/kv_copy"
run servebench --device cuda --out "$out"
run servebench-plot --results "$out"
# A GPU saturates at a much higher rate than an M1 Pro. Set RATES from the
# throughput above: about 0.4x, 0.8x, 1x, 1.2x and 1.6x of (tokens/s / 64).
run servebench-openloop --device cuda --out "$out/openloop" ${RATES:+--rates $RATES --shared-rates $RATES}
run servebench-plot --openloop "$out/openloop"
