"""The appendix tier: Mann-Kendall (Hamed-Rao), OLS-HAC, sign test, Wilcoxon on final values.

Reported next to the verdict, never part of it (ADR-0003 point 7): a non-significant trend test is
not evidence of no drift. Library calls do the arithmetic: statsmodels for OLS with Newey-West
errors and the Holm step-down, pymannkendall for the Hamed-Rao corrected Mann-Kendall test.
"""

import numpy as np
import pymannkendall as mk
import statsmodels.api as sm
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from scipy import stats
from statsmodels.stats.multitest import (
    multipletests,
)

from cgeval.core.errors import DegenerateSeriesError, PairingError
from cgeval.core.stats.agreement import LimitsOfAgreement, bland_altman

__all__ = ["SupportingStats", "holm_adjust", "supporting_stats"]

type _F64 = NDArray[np.float64]

_MIN_POINTS = 8
_DIFFS_NDIM = 2  # diffs[seed, step]


class SupportingStats(BaseModel):
    """The appendix numbers for one metric of one candidate against the reference."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ols_slope: float
    ols_slope_p: float
    mann_kendall_p: float
    mann_kendall_tau: float
    sen_slope: float
    sign_test_p: float
    wilcoxon_final_p: float
    final_agreement: LimitsOfAgreement
    dispersion_ratio_median: float
    dispersion_ratio_max: float
    grok_fisher_p: float
    wilcoxon_final_p_holm: float | None = None  # for a caller applying holm_adjust


def holm_adjust(p_values: _F64) -> _F64:
    """Holm step-down adjusted p-values over a family (the discovery claims, ADR-0003 point 6)."""
    if p_values.size == 0:
        raise DegenerateSeriesError("a Holm family needs at least one p-value")
    adjusted = multipletests(p_values, method="holm")[1]
    return np.asarray(adjusted, dtype=np.float64)


def _trend_tests(steps: _F64, mean_diff: _F64) -> tuple[float, float, float, float, float]:
    lags = max(1, int(4 * (steps.size / 100.0) ** (2.0 / 9.0)))
    fit = sm.OLS(mean_diff, sm.add_constant(steps)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    mk_result = mk.hamed_rao_modification_test(mean_diff)
    sen_per_index = float(mk_result.slope)
    step_gap = float(np.median(np.diff(steps)))
    return (
        float(fit.params[1]),
        float(fit.pvalues[1]),
        float(mk_result.p),
        float(mk_result.Tau),
        sen_per_index / step_gap,
    )


def _dispersion(diffs: _F64, aa_diffs: _F64) -> tuple[float, float]:
    candidate = np.sqrt(np.mean(np.square(diffs), axis=0))
    control = np.sqrt(np.mean(np.square(aa_diffs), axis=0))
    if np.any(control == 0.0):
        raise DegenerateSeriesError("the A/A series has zero RMS at a checkpoint")
    ratio = candidate / control
    return float(np.median(ratio)), float(np.max(ratio))


def supporting_stats(
    steps: _F64,
    diffs: _F64,
    aa_diffs: _F64,
    grokked: tuple[int, int],
    n_seeds: tuple[int, int],
) -> SupportingStats:
    """Compute the appendix tier for ``diffs`` ``[seed, t]`` against the A/A ``aa_diffs``.

    ``grokked`` and ``n_seeds`` are (candidate, reference) counts of seeds that grokked and seeds
    run. The trend tests run on the across-seed mean difference; the sign and Wilcoxon tests on
    the per-seed final differences. Raises ``PairingError`` when the grids differ and
    ``DegenerateSeriesError`` with fewer than 8 grid points or 3 seeds.
    """
    if diffs.ndim != _DIFFS_NDIM or diffs.shape != aa_diffs.shape or diffs.shape[1] != steps.size:
        raise PairingError(
            f"diffs {diffs.shape}, aa_diffs {aa_diffs.shape} and {steps.size} steps "
            + "must share one grid"
        )
    if steps.size < _MIN_POINTS:
        raise DegenerateSeriesError(f"need at least {_MIN_POINTS} grid points, got {steps.size}")
    final = diffs[:, -1]
    if not np.any(final):
        raise DegenerateSeriesError("every final difference is 0; same-key pairs are bitwise")
    ols_slope, ols_p, mk_p, tau, sen = _trend_tests(steps, diffs.mean(axis=0))
    nonzero = final[final != 0.0]
    sign_p = float(stats.binomtest(int((nonzero > 0).sum()), nonzero.size).pvalue)
    wilcoxon_p = float(stats.wilcoxon(final).pvalue)
    disp_median, disp_max = _dispersion(diffs, aa_diffs)
    cand_ok, ref_ok = grokked
    cand_n, ref_n = n_seeds
    fisher_p = float(
        stats.fisher_exact([[cand_ok, cand_n - cand_ok], [ref_ok, ref_n - ref_ok]]).pvalue
    )
    return SupportingStats(
        ols_slope=ols_slope,
        ols_slope_p=ols_p,
        mann_kendall_p=mk_p,
        mann_kendall_tau=tau,
        sen_slope=sen,
        sign_test_p=sign_p,
        wilcoxon_final_p=wilcoxon_p,
        final_agreement=bland_altman(final),
        dispersion_ratio_median=disp_median,
        dispersion_ratio_max=disp_max,
        grok_fisher_p=fisher_p,
    )
