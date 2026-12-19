import numpy as np
import pytest

from cgeval.core.errors import DegenerateSeriesError, PairingError
from cgeval.core.stats.agreement import bland_altman
from cgeval.core.stats.supporting import holm_adjust, supporting_stats


def test_limits_cover_the_requested_share_and_bracket_the_bias() -> None:
    rng = np.random.default_rng(0)
    diffs = rng.normal(0.5, 2.0, size=4000)
    loa = bland_altman(diffs)
    assert loa.bias == pytest.approx(0.5, abs=0.15)
    assert loa.half_width == pytest.approx(1.96 * 2.0, rel=0.05)
    inside = np.mean((diffs >= loa.lower) & (diffs <= loa.upper))
    assert inside == pytest.approx(0.95, abs=0.01)
    assert loa.lower_ci.contains(loa.lower) and loa.upper_ci.contains(loa.upper)
    assert loa.n == 4000


def test_limit_intervals_cover_the_true_limit_at_about_the_nominal_rate() -> None:
    rng = np.random.default_rng(1)
    true_upper = 1.959964 * 1.0
    hits = sum(
        bland_altman(rng.normal(0.0, 1.0, size=16)).upper_ci.contains(true_upper)
        for _ in range(400)
    )
    assert 0.90 <= hits / 400 <= 0.99


@pytest.mark.parametrize("diffs", [np.ones(2), np.ones(8), np.array([1.0, 2.0, np.nan])])
def test_degenerate_differences_are_refused(diffs: np.ndarray) -> None:
    with pytest.raises(DegenerateSeriesError):
        bland_altman(diffs)


def test_holm_adjusts_in_step_down_order() -> None:
    adjusted = holm_adjust(np.array([0.01, 0.04, 0.03]))
    assert adjusted == pytest.approx([0.03, 0.06, 0.06])
    with pytest.raises(DegenerateSeriesError):
        holm_adjust(np.array([]))


def _grid(n_seeds: int = 16, n_t: int = 60) -> tuple[np.ndarray, np.random.Generator]:
    return np.linspace(100.0, 6000.0, n_t), np.random.default_rng(2)


def test_a_linear_trend_is_seen_by_every_trend_test() -> None:
    steps, rng = _grid()
    aa = rng.normal(0, 1, size=(16, steps.size))
    drift = rng.normal(0, 1, size=(16, steps.size)) + 0.01 * steps
    out = supporting_stats(steps, drift, aa, grokked=(16, 16), n_seeds=(16, 16))
    assert out.ols_slope == pytest.approx(0.01, rel=0.2)
    assert out.sen_slope == pytest.approx(0.01, rel=0.2)
    assert out.mann_kendall_p < 0.01 and out.mann_kendall_tau > 0.5
    assert out.sign_test_p < 0.01 and out.wilcoxon_final_p < 0.01
    assert out.dispersion_ratio_max > 2.0


def test_a_null_pair_shows_no_trend() -> None:
    steps, rng = _grid()
    aa = rng.normal(0, 1, size=(16, steps.size))
    null = rng.normal(0, 1, size=(16, steps.size))
    out = supporting_stats(steps, null, aa, grokked=(14, 16), n_seeds=(16, 16))
    assert out.ols_slope_p > 0.01 and out.sign_test_p > 0.01
    assert 0.5 < out.dispersion_ratio_median < 2.0
    assert 0.0 <= out.grok_fisher_p <= 1.0


def test_mismatched_grids_and_short_series_are_refused() -> None:
    steps, rng = _grid()
    good = rng.normal(0, 1, size=(16, steps.size))
    with pytest.raises(PairingError):
        supporting_stats(steps, good, good[:, :-1], grokked=(1, 1), n_seeds=(2, 2))
    short = rng.normal(0, 1, size=(16, 5))
    with pytest.raises(DegenerateSeriesError):
        supporting_stats(steps[:5], short, short, grokked=(1, 1), n_seeds=(2, 2))


def test_all_zero_final_differences_are_refused_as_degenerate() -> None:
    steps, rng = _grid()
    diffs = rng.normal(0, 1, size=(16, steps.size))
    diffs[:, -1] = 0.0
    with pytest.raises(DegenerateSeriesError, match="final difference is 0"):
        supporting_stats(steps, diffs, diffs, grokked=(1, 1), n_seeds=(2, 2))
