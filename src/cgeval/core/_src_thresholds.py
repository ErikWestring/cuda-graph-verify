"""Verbatim excerpt of the reference trainer's ``src/grokking/validation/thresholds.py``.

The source's tolerance policy: onset agreement, convergence basket and same-architecture guard.
Never edit below the first marker; ``tests/contract/test_source_excerpts.py`` pins the code lines.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cgeval.core._src_preflight import CheckResult


# >>> source src/grokking/validation/thresholds.py:21-129 @1db9f078
# ── Pinned seed lists (never sampled — fixed for reproducibility) ─────────────
VALIDATION_SEEDS: tuple[int, ...] = (42, 43, 44, 45)  # smoke / parity / stage0
BENCHMARK_SEEDS: tuple[int, ...] = tuple(range(42, 52))  # 42…51 (10 seeds)
LEAKAGE_SEEDS: tuple[int, ...] = tuple(range(100, 116))  # 100…115 (16 lanes)
CANARY_SEED: int = 999  # replacement for lane 7 in the canary test
CANARY_LANE: int = 7  # index within LEAKAGE_SEEDS that the canary replaces

# ── Tolerances file (single source; missing file falls back to defaults below) ─
TOLERANCES_PATH: Path = Path("benchmark/validation/tolerances.json")

# ── Tier C: convergence (per seed, cross-runtime, same arch) ─────────────────
# A flush window = the metrics-offload cadence; phase markers are only known to
# this resolution, so agreement is judged to ±1 window.
FLUSH_WINDOW_STEPS = 1000

# The metric basket compared at/after MEMORIZED. grad_effective_rank is excluded
# (0.0 "not computed" sentinel under graph runtimes by design). Losses use
# torch.allclose semantics
# |a-b| <= atol + rtol*|b|; accuracies use a pure absolute tolerance.
#
# The absolute floor is LOAD-BEARING: post-MEMORIZED train_loss → ~0 with
# train_acc=1.0, where a pure relative tolerance demands ~1e-4 absolute agreement
# that documented cross-runtime reduction-order noise (cudagraph.md §11) violates
# by design — the false-FAIL class that flagged 12/12 healthy cells at loss≈0.01.
BASKET_LOSS_RTOL = 1e-2
BASKET_LOSS_ATOL = 2e-2  # raised from 1e-3: cross-runtime reduction-order noise at loss≈0
BASKET_ACC_ATOL = 2e-2  # raised from 1e-2: late-grokking seeds need settling time (0.988 vs 1.0)

# ── Tier C: median-step ratio tolerances (benchmark gate) ────────────────────
# These apply to the MEDIAN across seeds, making the gate robust to outlier seeds.
MEM_RATIO_TOL: float = 0.20  # memorized step: variant must be within ±20% of oracle median
GROK_RATIO_TOL: float = 0.20  # grokking step: >20% ratio → CONCERNING (not a gate)
GROK_COUNT_DELTA: int = 2  # grokking count: |oracle_n - variant_n| > 2 → CONCERNING
BASKET_LOSSES: tuple[str, ...] = ("train_loss", "test_loss")
BASKET_ACCS: tuple[str, ...] = ("train_acc", "test_acc")


def memorized_agrees(oracle_step: int | None, runtime_step: int | None) -> bool:
    """PRIMARY Tier-C anchor: do oracle and runtime reach MEMORIZED together?

    Both None (neither memorized) agrees; one None disagrees; both present must
    be within ±1 flush window.
    """
    if oracle_step is None or runtime_step is None:
        return oracle_step is None and runtime_step is None
    return abs(oracle_step - runtime_step) <= FLUSH_WINDOW_STEPS


def grok_agrees(oracle_step: int | None, runtime_step: int | None) -> bool:
    """Grokking agreement — same rule as memorization. Gated ONLY on the
    2×-WD-spike grokking cells; elsewhere grok_step is reported, not gated."""
    return memorized_agrees(oracle_step, runtime_step)


def check_onset_within_tol(
    o_step: int | None,
    v_step: int | None,
    tol: dict[str, Any] | None = None,
    name: str = "onset",
) -> CheckResult:
    """PASS iff both sides agree on a step within max(onset_abs_floor, onset_rel·oracle).

    ``tol`` is the parsed tolerances.json (``parity.load_tolerances``): a free-form
    nested dict whose shape is owned by that file, hence ``Any``.
    """
    p = (tol or {}).get("parity", {})
    if o_step is None and v_step is None:
        return CheckResult(name, "PASS", observed="both null")
    if o_step is None or v_step is None:
        return CheckResult(name, "FAIL", observed=f"oracle={o_step} variant={v_step}")
    allowed = max(p.get("onset_abs_floor", 50), p.get("onset_rel", 0.1) * o_step)
    delta = abs(v_step - o_step)
    return CheckResult(name, "PASS" if delta <= allowed else "FAIL", observed=delta, threshold=allowed)


def basket_agrees(oracle: dict[str, float], runtime: dict[str, float]) -> tuple[bool, str, float]:
    """Do the basket metrics tell the same story? Returns (ok, worst_metric, worst_delta).

    Losses compared by allclose tolerance |a-b| <= atol + rtol*|b| (the atol floor
    is what keeps loss→0 from false-failing), accuracies by absolute. worst_delta is
    each metric's |Δ| normalised by its own tolerance (so 1.0 = exactly at the limit,
    comparable across metrics). A metric missing from either side is skipped (the
    completeness auditor owns presence).
    """
    worst_metric, worst_norm_delta = "", 0.0
    ok = True
    for name in BASKET_LOSSES:
        if name in oracle and name in runtime:
            tol = BASKET_LOSS_ATOL + BASKET_LOSS_RTOL * abs(oracle[name])
            norm = abs(runtime[name] - oracle[name]) / tol
            if norm > worst_norm_delta:
                worst_metric, worst_norm_delta = name, norm
            ok = ok and norm <= 1.0
    for name in BASKET_ACCS:
        if name in oracle and name in runtime:
            ad = abs(runtime[name] - oracle[name])
            if ad / BASKET_ACC_ATOL > worst_norm_delta:
                worst_metric, worst_norm_delta = name, ad / BASKET_ACC_ATOL
            ok = ok and ad <= BASKET_ACC_ATOL
    return ok, worst_metric, worst_norm_delta


def same_arch_or_raise(device_a: str, device_b: str) -> None:
    """Refuse to gate cells from different GPU archs (torch device-name strings)."""
    if device_a != device_b:
        raise ValueError(
            f"cross-arch comparison forbidden: '{device_a}' vs '{device_b}' — "
            "Tier-C gates hold within one arch only (see design §4)"
        )
# <<< source
