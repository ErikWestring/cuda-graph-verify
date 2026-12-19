#!/usr/bin/env bash
# The gate: lint, format, types, layer contracts, tests (CPU only).
set -euo pipefail
# The excerpt hash test also checks every excerpt against the source repo when it is checked out;
# set CGEVAL_SOURCE_REPO to its path to enable that check (it is skipped otherwise).
# GPU tests run on the RTX 4090 only: pin it by UUID, resolved by name, so device order cannot move
# it. Set CUDA_VISIBLE_DEVICES yourself to use another device; set it empty or to -1 to hide every GPU.
if [[ -z "${CUDA_VISIBLE_DEVICES+set}" ]] && command -v nvidia-smi > /dev/null; then
    CUDA_VISIBLE_DEVICES="$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader |
        awk -F', ' '/RTX 4090/ {print $1; exit}')"
    export CUDA_VISIBLE_DEVICES
fi
uv run ruff check .
uv run ruff format --check .
# No lint, type or semgrep suppression comments; fix the cause. The pinned _src_ excerpts keep the
# source's own bytes and are exempt.
for root in src tests scripts; do
    uv run python scripts/count_suppressions.py "$root" || {
        echo "suppression comments are forbidden: fix the cause" >&2
        exit 1
    }
done
# Every suppression comment under src/ must be named, with a reason, in the allowlist (cap 25).
uv run python scripts/check_suppression_allowlist.py
uv run lint-imports
# The publish-gate groups that need no network or history rewrite: a wording or format regression
# fails here, not at publish time.
for group in tree docs config format; do
    uv run python scripts/publish_check.py "$group" --no-external
done
# The gate must stay under 30 s, so the type check runs beside the tests, its output in a log
# printed only on failure. The semgrep registry rules need the network: `make semgrep`, by hand.
static_logs=$(mktemp -d)
trap 'kill $(jobs -p) 2>/dev/null || true; rm -rf "$static_logs"' EXIT
uv run basedpyright > "$static_logs/basedpyright.log" 2>&1 &
pyright_pid=$!
# Floor 99%: the CPU-only gate measures the repo's own code (_src_* pasted modules are omitted).
# pytest-xdist gets six workers, or one per core on a smaller machine (a 4-core CI runner), and
# never "auto"; one compute thread per worker keeps torch and BLAS from oversubscribing them, and
# the sys.monitoring coverage core (Python 3.12+) cuts the tracing overhead.
workers=$(( $(nproc) < 6 ? $(nproc) : 6 ))
COVERAGE_CORE=sysmon OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    uv run pytest -q -n "$workers" -m "not gpu and not e2e" --cov=cgeval --cov-fail-under=99
wait "$pyright_pid" || { cat "$static_logs/basedpyright.log"; exit 1; }
