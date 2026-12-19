#!/usr/bin/env bash
# Run the coloured stale-batch demo on the first GPU. Usage: scripts/demo_catch_bug.sh [out-file]
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0 ALLOW_BUSY_GPU=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
uv run --no-sync python -W ignore utils/demo_stale_batch.py 2>/dev/null |
    grep -vE '^(Moving model|Changing model)' | tee "${1:-/dev/null}"
