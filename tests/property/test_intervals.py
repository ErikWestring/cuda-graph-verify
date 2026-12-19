import itertools

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cgeval.core.errors import DegenerateSeriesError
from cgeval.core.stats.intervals import (
    _signed_rank_cdf,
    bca_cluster,
    hodges_lehmann_ci,
    hodges_lehmann_estimate,
    t_interval,
)

_values = st.lists(st.floats(-100, 100), min_size=8, max_size=20).map(
    lambda v: np.array(v, dtype=np.float64)
)


@given(_values)
def test_hl_ci_brackets_the_point_estimate(x: np.ndarray) -> None:
    ci = hodges_lehmann_ci(x, 0.90)
    assert ci.lo <= hodges_lehmann_estimate(x) <= ci.hi


@given(_values)
def test_wider_level_gives_a_wider_interval(x: np.ndarray) -> None:
    narrow, wide = hodges_lehmann_ci(x, 0.90), hodges_lehmann_ci(x, 0.95)
    assert wide.lo <= narrow.lo and narrow.hi <= wide.hi


def test_hl_ci_covers_the_true_centre_at_the_nominal_rate() -> None:
    rng = np.random.default_rng(0)
    hits = sum(hodges_lehmann_ci(rng.normal(0.3, 1.0, 16), 0.90).contains(0.3) for _ in range(1000))
    assert hits / 1000 >= 0.88


def test_exact_cdf_matches_scipy_for_small_n() -> None:
    from scipy import stats

    x = np.array([0.5, 1.2, -0.3, 2.0, 0.9, 1.4, 0.2, 1.1], dtype=np.float64)
    ci = hodges_lehmann_ci(x, 0.90)
    inside = stats.wilcoxon(x - (ci.lo + 1e-9), method="exact").pvalue
    outside = stats.wilcoxon(x - (ci.lo - 1e-9), method="exact").pvalue
    assert inside >= 0.10 > outside


@pytest.mark.parametrize("n", [8, 11, 14, 16])
def test_both_interval_ends_match_scipy_exact_test_inversion(n: int) -> None:
    """The interval is the set of shifts the exact Wilcoxon test keeps at the level."""
    from scipy import stats

    x = np.random.default_rng(n).normal(0.4, 1.0, n)
    ci = hodges_lehmann_ci(x, 0.90)
    eps = 1e-9

    def p_at(shift: float) -> float:
        return float(stats.wilcoxon(x - shift, method="exact").pvalue)

    assert p_at(ci.lo + eps) >= 0.10 > p_at(ci.lo - eps)
    assert p_at(ci.hi - eps) >= 0.10 > p_at(ci.hi + eps)


@pytest.mark.parametrize("n", range(1, 13))
def test_signed_rank_cdf_matches_brute_force_enumeration(n: int) -> None:
    """Every sign pattern over ranks 1..n is equally likely under H0; count T+ directly."""
    t_plus = [
        sum(rank for rank, positive in zip(range(1, n + 1), signs, strict=True) if positive)
        for signs in itertools.product((False, True), repeat=n)
    ]
    counts = np.bincount(np.array(t_plus, dtype=np.int64), minlength=n * (n + 1) // 2 + 1)
    np.testing.assert_allclose(_signed_rank_cdf(n), np.cumsum(counts) / 2.0**n, rtol=0, atol=1e-15)


def test_too_few_values_for_the_level_raises() -> None:
    with pytest.raises(DegenerateSeriesError):
        hodges_lehmann_ci(np.array([1.0, 2.0, 3.0]), 0.95)


def test_t_interval_is_centred_on_the_mean() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0])
    ci = t_interval(x, 0.95)
    assert ci.contains(2.5) and abs((ci.lo + ci.hi) / 2 - 2.5) < 1e-12


@settings(deadline=None, max_examples=10)
@given(_values)
def test_bca_is_reproducible_for_a_fixed_rng_seed(x: np.ndarray) -> None:
    if np.ptp(x) == 0.0:
        return
    try:
        a = bca_cluster(x, lambda v: float(np.mean(v)), 0.95, 7)
    except DegenerateSeriesError:
        with pytest.raises(DegenerateSeriesError):
            bca_cluster(x, lambda v: float(np.mean(v)), 0.95, 7)
        return
    b = bca_cluster(x, lambda v: float(np.mean(v)), 0.95, 7)
    assert a == b


def test_bca_on_a_subnormal_spread_raises_instead_of_returning_nan() -> None:
    x = np.array([0.0] * 7 + [4.590037436040688e-217])
    with pytest.raises(DegenerateSeriesError, match="not finite"):
        bca_cluster(x, lambda v: float(np.mean(v)), 0.95, 7)
