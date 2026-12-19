"""Intervals and estimates: every reported number carries its n, its interval and its method.

Exact Hodges-Lehmann (Walsh-average) interval, cluster BCa bootstrap and a t interval.
"""

from collections.abc import Callable
from enum import Enum

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import stats

from cgeval.core.errors import DegenerateSeriesError

__all__ = [
    "Estimate",
    "Interval",
    "IntervalMethod",
    "bca_cluster",
    "hodges_lehmann_ci",
    "hodges_lehmann_estimate",
    "t_interval",
]

_MIN_T_VALUES = 2  # a standard error needs one degree of freedom

type _F64 = NDArray[np.float64]


class IntervalMethod(Enum):
    """How an interval was built."""

    HL_EXACT = "hodges_lehmann_exact_signed_rank"
    BCA_CLUSTER = "bca_cluster_bootstrap"
    T = "student_t"
    BLAND_ALTMAN = "bland_altman_limit_ci"
    NOT_COMPUTED = "not_computed"  # a placeholder where no measurement exists (a withheld row)


class Interval(BaseModel):
    """A two-sided interval at ``level`` and how it was built."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    lo: float
    hi: float
    level: float
    method: IntervalMethod

    @model_validator(mode="after")
    def _check_bounds(self) -> "Interval":
        if not self.lo <= self.hi:
            raise ValueError(f"interval lo {self.lo} is above hi {self.hi}")
        if not 0.0 < self.level < 1.0:
            raise ValueError(f"interval level {self.level} is not inside (0, 1)")
        return self

    def contains(self, x: float) -> bool:
        """True when ``x`` lies inside the closed interval."""
        return self.lo <= x <= self.hi

    def inside(self, lo: float, hi: float) -> bool:
        """True when the whole interval lies inside ``[lo, hi]``."""
        return lo <= self.lo and self.hi <= hi


class Estimate(BaseModel):
    """A point estimate with its intervals, sample size and unit."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    point: float
    intervals: tuple[Interval, ...]
    n: int = Field(ge=1)
    unit: str


def _walsh_averages(x: _F64) -> _F64:
    i, j = np.triu_indices(x.size)
    return np.sort((x[i] + x[j]) / 2.0)


def hodges_lehmann_estimate(x: _F64) -> float:
    """Median of the Walsh averages: the Hodges-Lehmann one-sample location estimate."""
    return float(np.median(_walsh_averages(x)))


def _signed_rank_cdf(n: int) -> _F64:
    """P(T+ <= c) for c = 0..n(n+1)/2 under H0, by dynamic programming over ranks 1..n."""
    top = n * (n + 1) // 2
    counts = np.zeros(top + 1)
    counts[0] = 1.0
    for rank in range(1, n + 1):
        counts[rank:] = counts[rank:] + counts[:-rank].copy() if rank <= top else counts[rank:]
    return np.cumsum(counts) / 2.0**n


def hodges_lehmann_ci(x: _F64, level: float) -> Interval:
    """Exact distribution-free interval for the HL estimate (symmetry assumed).

    The bounds are order statistics of the Walsh averages; coverage is at least ``level``.
    Raises ``DegenerateSeriesError`` when ``x`` is too short for two-sided ``level`` coverage.
    """
    n = int(x.size)
    alpha = 1.0 - level
    cdf = _signed_rank_cdf(n)
    below = np.flatnonzero(cdf <= alpha / 2.0)
    if below.size == 0:
        raise DegenerateSeriesError(f"n={n} is too small for an exact {level:.0%} interval")
    k = int(below[-1]) + 1
    walsh = _walsh_averages(x)
    return Interval(
        lo=float(walsh[k - 1]),
        hi=float(walsh[walsh.size - k]),
        level=level,
        method=IntervalMethod.HL_EXACT,
    )


def t_interval(x: _F64, level: float) -> Interval:
    """Student-t interval for the mean of ``x`` (used on log ratios)."""
    if x.size < _MIN_T_VALUES:
        raise DegenerateSeriesError(f"a t interval needs at least {_MIN_T_VALUES} values")
    sem = float(stats.sem(x))
    lo, hi = stats.t.interval(level, x.size - 1, loc=float(np.mean(x)), scale=sem)
    return Interval(lo=float(lo), hi=float(hi), level=level, method=IntervalMethod.T)


def bca_cluster(
    per_seed: _F64, statistic: Callable[[_F64], float], level: float, rng_seed: int
) -> Interval:
    """BCa bootstrap interval, resampling whole seeds (the cluster) with a fixed RNG seed.

    Raises ``DegenerateSeriesError`` when the bootstrap distribution is too degenerate for BCa
    (scipy then returns NaN bounds, e.g. a spread far below float resolution). Identical
    per-seed values give the exact answer instead: every resample equals the sample, so the
    bootstrap distribution is a point mass and the interval is that point.
    """
    if per_seed.size > 0 and np.ptp(per_seed) == 0.0:
        point = statistic(per_seed)
        return Interval(lo=point, hi=point, level=level, method=IntervalMethod.BCA_CLUSTER)

    def _stat(v: _F64) -> float:
        return statistic(v)

    result = stats.bootstrap(
        (per_seed,),
        _stat,
        vectorized=False,
        confidence_level=level,
        method="BCa",
        random_state=np.random.default_rng(rng_seed),
    )
    ci = result.confidence_interval
    if not (np.isfinite(ci.low) and np.isfinite(ci.high)):
        raise DegenerateSeriesError(
            f"BCa bounds are not finite ({ci.low}, {ci.high}); the per-seed values are degenerate"
        )
    return Interval(
        lo=float(ci.low), hi=float(ci.high), level=level, method=IntervalMethod.BCA_CLUSTER
    )
