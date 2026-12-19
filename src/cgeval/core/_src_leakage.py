"""Verbatim excerpt of the reference trainer's ``src/grokking/validation/leakage.py``.

The source's cross-seed leakage graders: batched versus singleton (Test A), the lane-7 canary
(Test B) and their adjudication. Never edit below the first marker;
``tests/contract/test_source_excerpts.py`` pins the code lines.
"""

from __future__ import annotations

import math
from typing import Any

from cgeval.core._src_preflight import CheckResult
from cgeval.core._src_thresholds import CANARY_LANE, LEAKAGE_SEEDS


# >>> source src/grokking/validation/leakage.py:29-148 @1db9f078
# Tolerances for Test A per-checkpoint comparisons.
_A_TOTAL_PARAM_NORM_ATOL = 1e-4
_A_GRAD_COS_SIM_ATOL = 1e-3
_A_CHECKPOINTS: tuple[int, ...] = (100, 500, 1000)


def grade_batch_vs_singleton(
    batched: dict[int, list[dict[str, Any]]],
    singles: dict[int, list[dict[str, Any]]],
    checkpoints: tuple[int, ...] = _A_CHECKPOINTS,
) -> list[CheckResult]:
    """Test A: per seed at each checkpoint, total_param_norm and grad_cos_sim agree.

    batched/singles: seed → list of row dicts (from scalars.jsonl).
    """
    results: list[CheckResult] = []
    for seed in sorted(set(batched) & set(singles)):
        b_rows = {r["step"]: r for r in batched[seed] if "step" in r}
        s_rows = {r["step"]: r for r in singles[seed] if "step" in r}
        for ckpt in checkpoints:
            if ckpt not in b_rows or ckpt not in s_rows:
                results.append(
                    CheckResult(
                        f"test_A:seed{seed}@{ckpt}",
                        "SKIP",
                        observed=f"missing row: batched={ckpt in b_rows} singleton={ckpt in s_rows}",
                    )
                )
                continue
            for col, atol in (("total_param_norm", _A_TOTAL_PARAM_NORM_ATOL), ("grad_cos_sim", _A_GRAD_COS_SIM_ATOL)):
                b_val = b_rows[ckpt].get(col)
                s_val = s_rows[ckpt].get(col)
                if b_val is None or s_val is None:
                    continue
                delta = abs(b_val - s_val)
                name = f"test_A:seed{seed}:{col}@{ckpt}"
                if delta <= atol:
                    results.append(CheckResult(name, "PASS", observed=delta, threshold=atol))
                else:
                    results.append(CheckResult(name, "FAIL", observed=delta, threshold=atol))
    return results


def _bit_same(a: object, b: object) -> bool:
    # NaN on both sides = same: step-0 rows carry NaN for metrics not yet computed (e.g.
    # gpar_cos_fourier, grad_effective_rank); NaN != NaN read that as coupling.
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def grade_canary(
    rows_a: dict[int, list[dict[str, Any]]],
    rows_b: dict[int, list[dict[str, Any]]],
    swapped_lane_seed: int = LEAKAGE_SEEDS[CANARY_LANE],
) -> list[CheckResult]:
    """Test B: 15 unchanged lanes must be bit-identical between batch A and batch B.

    rows_a: seed → rows for the original batch (seeds 100-115).
    rows_b: seed → rows for the canary batch (lane 7 → seed 999, rest unchanged).
    swapped_lane_seed: the seed that was replaced (excluded from comparison).
    """
    results: list[CheckResult] = []
    seeds_to_check = [s for s in sorted(set(rows_a) & set(rows_b)) if s != swapped_lane_seed]
    for seed in seeds_to_check:
        a_rows = rows_a[seed]
        b_rows = rows_b[seed]
        if len(a_rows) != len(b_rows):
            results.append(
                CheckResult(
                    f"test_B:seed{seed}:len_mismatch",
                    "FAIL",
                    observed=f"a={len(a_rows)} b={len(b_rows)}",
                )
            )
            continue
        for r_a, r_b in zip(a_rows, b_rows, strict=True):
            step = r_a.get("step", "?")
            for col in r_a:
                if col not in r_b:
                    continue
                a_val, b_val = r_a[col], r_b[col]
                if not _bit_same(a_val, b_val):
                    results.append(
                        CheckResult(
                            f"test_B:seed{seed}:{col}@step{step}",
                            "FAIL",
                            observed=f"a={a_val} b={b_val}",
                        )
                    )
                    # One failure per seed is enough to establish coupling.
                    break
            else:
                continue
            break
    if not results:
        results.append(CheckResult("test_B:canary", "PASS"))
    return results


def adjudicate_leakage(a_results: list[CheckResult], b_results: list[CheckResult]) -> CheckResult:
    """Combine Test A and Test B into a single leakage verdict.

    B FAIL  → FAIL (leakage — lanes couple; blocks all cells of this variant).
    A FAIL + B PASS → WARN (numeric noise in batched kernel; lanes independent).
    Both PASS → PASS.
    """
    b_fail = any(r.verdict == "FAIL" for r in b_results)
    a_fail = any(r.verdict == "FAIL" for r in a_results)
    if b_fail:
        first = next(r for r in b_results if r.verdict == "FAIL")
        return CheckResult("leakage", "FAIL", observed=f"canary coupling: {first.name} {first.observed}")
    if a_fail:
        first = next(r for r in a_results if r.verdict == "FAIL")
        return CheckResult(
            "leakage",
            "WARN",
            observed=f"batched-vs-singleton numeric noise (lanes independent): {first.name} delta={first.observed}",
        )
    return CheckResult("leakage", "PASS")
# <<< source
