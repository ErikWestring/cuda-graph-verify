"""Verbatim excerpt of the reference trainer's ``src/grokking/validation/preflight.py``.

The source's same-start preflight checks: init identity, split identity, self-determinism and
derived columns. Never edit below the first marker; ``tests/contract/test_source_excerpts.py`` pins
the code lines.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


# >>> source src/grokking/validation/preflight.py:22-180 @1db9f078
@dataclass(frozen=True)
class CheckResult:
    """One grading outcome.  verdict ∈ {PASS, FAIL, WARN, SKIP}."""

    name: str
    verdict: str  # "PASS" | "FAIL" | "WARN" | "SKIP"
    observed: float | str | None = None
    threshold: float | str | None = None
    seed: int | None = None


def _init_cols() -> tuple[str, ...]:
    """norm_W_* columns + total_param_norm, derived from ScalarMetrics (never a literal list)."""
    from grokking.metrics import ScalarMetrics

    norm_w = tuple(f for f in ScalarMetrics.model_fields if f.startswith("norm_W_"))
    return (*norm_w, "total_param_norm")


def check_init_identity(oracle_row: dict[str, Any], variant_row: dict[str, Any]) -> list[CheckResult]:
    """Compare first logged row: 9 norm_W_* + total_param_norm, exact float ==.

    One CheckResult per column.  FAIL includes the column name and both values.
    """
    results: list[CheckResult] = []
    for col in _init_cols():
        o_val = oracle_row.get(col)
        v_val = variant_row.get(col)
        if o_val is None or v_val is None:
            results.append(CheckResult(f"init_identity:{col}", "SKIP", observed=f"oracle={o_val} variant={v_val}"))
            continue
        if o_val == v_val:
            results.append(CheckResult(f"init_identity:{col}", "PASS", observed=v_val, threshold=o_val))
        else:
            results.append(
                CheckResult(
                    f"init_identity:{col}",
                    "FAIL",
                    observed=f"oracle={o_val} variant={v_val}",
                    threshold=0.0,
                )
            )
    return results


def split_hash(train_idx: Sequence[int], test_idx: Sequence[int]) -> str:
    """SHA-256 of the sorted train|test index pair (order-insensitive within each set)."""
    train_str = ",".join(map(str, sorted(train_idx)))
    test_str = ",".join(map(str, sorted(test_idx)))
    return hashlib.sha256(f"{train_str}|{test_str}".encode()).hexdigest()


def check_split_identity(hash_oracle: str, hash_variant: str) -> CheckResult:
    """PASS iff oracle and variant have the same train/test split."""
    if hash_oracle == hash_variant:
        return CheckResult("split_identity", "PASS", observed=hash_variant, threshold=hash_oracle)
    return CheckResult("split_identity", "FAIL", observed=hash_variant, threshold=hash_oracle)


def check_self_determinism(
    rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]]
) -> tuple[list[CheckResult], dict[str, float]]:
    """Oracle run twice: all columns bit-identical per row.

    Returns (checks, max_delta_per_col).  max_delta_per_col floors the envelope `a`
    in WI-3: if pytorch itself has float nondeterminism, parity can't demand better.
    """
    results: list[CheckResult] = []
    max_deltas: dict[str, float] = {}

    if len(rows_a) != len(rows_b):
        return [CheckResult("self_determinism", "FAIL", observed=f"len_a={len(rows_a)} len_b={len(rows_b)}")], {}

    divergent_cols: set[str] = set()
    for r_a, r_b in zip(rows_a, rows_b):
        for col in r_a:
            if col not in r_b:
                continue
            a_val, b_val = r_a[col], r_b[col]
            # Non-numeric values (phase string) compared as equality.
            if isinstance(a_val, float) and isinstance(b_val, float):
                delta = abs(a_val - b_val)
                if delta > max_deltas.get(col, 0.0):
                    max_deltas[col] = delta
                if a_val != b_val:
                    divergent_cols.add(col)
            elif a_val != b_val:
                divergent_cols.add(col)

    if divergent_cols:
        results.append(
            CheckResult(
                "self_determinism",
                "WARN",
                observed=f"nondeterministic columns: {sorted(divergent_cols)[:5]}",
            )
        )
    else:
        results.append(CheckResult("self_determinism", "PASS"))
    return results, max_deltas


def check_derived_columns(rows: list[dict[str, Any]]) -> list[CheckResult]:
    """Every row: generalization_gap and c_eff_W_in must match their derivation.

    generalization_gap == test_loss - train_loss  (atol 1e-6 * max(1, |test_loss|))
    c_eff_W_in == grad_norm_W_in / sqrt(vhat_norm_W_in)  when vhat_norm_W_in > 0
                == 0.0                                    when vhat_norm_W_in == 0
    """
    results: list[CheckResult] = []
    gap_errs: list[float] = []
    ceff_errs: list[float] = []

    for row in rows:
        tl = row.get("test_loss", 0.0)
        rl = row.get("train_loss", 0.0)
        gap = row.get("generalization_gap")
        if gap is not None and isinstance(gap, float):
            expected = tl - rl
            atol = 1e-6 * max(1.0, abs(tl))
            delta = abs(gap - expected)
            if delta > atol:
                gap_errs.append(delta)

        gn = row.get("grad_norm_W_in", 0.0)
        vn = row.get("vhat_norm_W_in", 0.0)
        ce = row.get("c_eff_W_in", 0.0)
        if vn > 0.0:
            expected_ce = gn / math.sqrt(vn)
            err = abs(ce - expected_ce) / max(abs(expected_ce), 1e-8)
            if err > 1e-5:
                ceff_errs.append(err)
        elif ce != 0.0:
            ceff_errs.append(abs(ce))

    if gap_errs:
        results.append(
            CheckResult(
                "derived:generalization_gap",
                "FAIL",
                observed=f"max_delta={max(gap_errs):.2e}",
                threshold="1e-6*max(1,|test_loss|)",
            )
        )
    else:
        results.append(CheckResult("derived:generalization_gap", "PASS"))

    if ceff_errs:
        results.append(
            CheckResult(
                "derived:c_eff_W_in",
                "FAIL",
                observed=f"max_relerr={max(ceff_errs):.2e}",
                threshold="1e-5",
            )
        )
    else:
        results.append(CheckResult("derived:c_eff_W_in", "PASS"))
    return results
# <<< source
