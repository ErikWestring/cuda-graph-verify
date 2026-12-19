"""Bland-Altman limits of agreement with confidence intervals on the limits.

The A/A margins are built from this: two correct implementations (eager CPU and eager GPU) differ
by a bias and a spread, and ``half_width`` is how far apart a correct pair may sit.
"""

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from scipy import stats

from cgeval.core.errors import DegenerateSeriesError
from cgeval.core.stats.intervals import Interval, IntervalMethod

__all__ = ["LimitsOfAgreement", "bland_altman"]

_MIN_DIFFS = 3  # the limits' CIs need n - 1 >= 2 degrees of freedom

type _F64 = NDArray[np.float64]


class LimitsOfAgreement(BaseModel):
    """Bias and limits ``bias +- half_width`` of paired differences, each limit with its CI."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bias: float
    lower: float
    upper: float
    half_width: float
    lower_ci: Interval
    upper_ci: Interval
    n: int


def _limit_ci(limit: float, se: float, n: int, level: float) -> Interval:
    half = float(stats.t.ppf(0.5 + level / 2.0, n - 1)) * se
    return Interval(
        lo=limit - half, hi=limit + half, level=level, method=IntervalMethod.BLAND_ALTMAN
    )


def bland_altman(diffs: _F64, coverage: float = 0.95, level: float = 0.95) -> LimitsOfAgreement:
    """Limits of agreement of paired differences ``diffs`` (Bland and Altman 1999).

    ``coverage`` is the share of differences the limits should contain; ``level`` the confidence
    of the interval on each limit. Raises ``DegenerateSeriesError`` for fewer than three
    differences, non-finite values or zero spread (the limits would collapse to a point).
    """
    n = int(diffs.size)
    if n < _MIN_DIFFS:
        raise DegenerateSeriesError(
            f"limits of agreement need at least {_MIN_DIFFS} differences, got {n}"
        )
    if not np.all(np.isfinite(diffs)):
        raise DegenerateSeriesError("differences must be finite")
    sd = float(np.std(diffs, ddof=1))
    if sd == 0.0:
        raise DegenerateSeriesError("every difference is equal; the limits of agreement collapse")
    bias = float(np.mean(diffs))
    z = float(stats.norm.ppf(0.5 + coverage / 2.0))
    se = sd * float(np.sqrt(1.0 / n + z * z / (2.0 * (n - 1))))
    lower, upper = bias - z * sd, bias + z * sd
    return LimitsOfAgreement(
        bias=bias,
        lower=lower,
        upper=upper,
        half_width=z * sd,
        lower_ci=_limit_ci(lower, se, n, level),
        upper_ci=_limit_ci(upper, se, n, level),
        n=n,
    )
