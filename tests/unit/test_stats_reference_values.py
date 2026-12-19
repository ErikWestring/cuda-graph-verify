"""Independent reference values for the supporting statistics.

Each expected value is computed here by a different route than the implementation: exhaustive
enumeration for the exact Wilcoxon p, the Holm definition written out for ``holm_adjust`` and a
hand-written BCa (Efron 1987) for the cluster bootstrap.
"""

import itertools
from statistics import NormalDist

import numpy as np
import pytest
from scipy import stats

from cgeval.core.stats.intervals import bca_cluster
from cgeval.core.stats.supporting import holm_adjust

_NORM = NormalDist()


def _exact_wilcoxon_two_sided_p(x: list[float]) -> float:
    """Enumerate every sign assignment of the ranks; two-sided p from the observed |W - mean|."""
    ranks = stats.rankdata(np.abs(x))
    observed_plus = float(ranks[np.asarray(x) > 0].sum())
    centre = ranks.sum() / 2.0
    hits = sum(
        abs(sum(r for r, s in zip(ranks, signs, strict=True) if s) - centre)
        >= abs(observed_plus - centre) - 1e-12
        for signs in itertools.product([False, True], repeat=len(x))
    )
    return hits / 2 ** len(x)


def test_wilcoxon_exact_p_matches_enumeration() -> None:
    x = [1.2, -0.4, 2.9, 0.7, 3.3, -1.1, 4.0, 0.2, 2.2]
    assert float(stats.wilcoxon(x).pvalue) == pytest.approx(_exact_wilcoxon_two_sided_p(x))


def test_holm_matches_its_definition() -> None:
    p = np.array([0.01, 0.04, 0.03, 0.005])
    order = np.argsort(p)
    m = p.size
    expected = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        expected[idx] = min(1.0, running)
    np.testing.assert_allclose(holm_adjust(p), expected, rtol=0.0, atol=0.0)


def _bca(
    x: np.ndarray, level: float, n_resamples: int, rng: np.random.Generator
) -> tuple[float, float]:
    n = x.size
    theta = float(np.mean(x))
    boot = np.sort([np.mean(rng.choice(x, size=n)) for _ in range(n_resamples)])
    z0 = _NORM.inv_cdf(float(np.mean(boot < theta)))
    jack = np.array([np.mean(np.delete(x, i)) for i in range(n)])
    d = jack.mean() - jack
    acc = float(np.sum(d**3) / (6.0 * np.sum(d**2) ** 1.5))
    alpha = (1.0 - level) / 2.0
    bounds: list[float] = []
    for a in (alpha, 1.0 - alpha):
        za = _NORM.inv_cdf(a)
        adj = _NORM.cdf(z0 + (z0 + za) / (1.0 - acc * (z0 + za)))
        bounds.append(float(np.quantile(boot, adj)))
    return bounds[0], bounds[1]


def test_bca_cluster_matches_a_hand_written_bca_on_a_skewed_sample() -> None:
    x = np.random.default_rng(3).lognormal(0.0, 0.8, size=24)
    ours = bca_cluster(x, lambda v: float(np.mean(v)), 0.95, rng_seed=0)
    lo, hi = _bca(x, 0.95, 20000, np.random.default_rng(11))
    assert ours.lo == pytest.approx(lo, rel=0.03)
    assert ours.hi == pytest.approx(hi, rel=0.03)
