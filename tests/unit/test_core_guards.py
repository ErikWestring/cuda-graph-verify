"""Input guards of the pure statistics core, each as a passing call and a refused one.

Every test runs the real function on real numpy arrays: the good input returns a value, the bad
one raises the module's own error type with a message naming what was wrong.
"""

from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from cgeval.core.errors import DegenerateSeriesError, MarginInputError
from cgeval.core.numerics.ulp import ulp_distance
from cgeval.core.phase_fsm import phase_onsets
from cgeval.core.stats.intervals import t_interval
from cgeval.core.stats.supporting import supporting_stats

_STEPS = np.arange(16, dtype=np.float64)


def test_ulp_distance_of_equal_float32_arrays_is_zero() -> None:
    x = np.array([1.0, 2.0], dtype=np.float32)
    assert ulp_distance(x, x).tolist() == [0, 0]


def test_ulp_distance_refuses_float64_input() -> None:
    x = cast("NDArray[np.float32]", np.array([1.0], dtype=np.float64))
    with pytest.raises(MarginInputError, match="float32"):
        _ = ulp_distance(x, x)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_ulp_distance_refuses_a_non_finite_element(bad: float) -> None:
    good = np.array([1.0, 2.0], dtype=np.float32)
    broken = np.array([1.0, bad], dtype=np.float32)
    with pytest.raises(MarginInputError, match="non-finite"):
        _ = ulp_distance(good, broken)


def test_phase_onsets_marks_the_first_step_each_phase_is_reached() -> None:
    steps = np.array([0, 10, 20], dtype=np.int64)
    codes = np.array([[0, 1, 1]], dtype=np.int64)
    assert phase_onsets(steps, codes)[0, :2].tolist() == [0, 10]


@pytest.mark.parametrize("codes", [np.zeros((2, 4), dtype=np.int64), np.zeros(3, dtype=np.int64)])
def test_phase_onsets_refuses_codes_that_do_not_match_the_steps(codes: NDArray[np.int64]) -> None:
    steps = np.array([0, 10, 20], dtype=np.int64)
    with pytest.raises(ValueError, match="does not match"):
        _ = phase_onsets(steps, codes)


def test_t_interval_of_three_values_brackets_their_mean() -> None:
    out = t_interval(np.array([1.0, 2.0, 3.0]), 0.95)
    assert out.lo < 2.0 < out.hi


def test_t_interval_refuses_a_single_value() -> None:
    with pytest.raises(DegenerateSeriesError, match="t interval"):
        _ = t_interval(np.array([1.0]), 0.95)


def test_supporting_stats_refuses_an_a_a_control_with_zero_rms() -> None:
    rng = np.random.default_rng(0)
    diffs = rng.normal(size=(5, 16))
    with pytest.raises(DegenerateSeriesError, match="zero RMS"):
        _ = supporting_stats(_STEPS, diffs, np.zeros_like(diffs), (5, 5), (5, 5))


def test_supporting_stats_accepts_a_nonzero_a_a_control() -> None:
    rng = np.random.default_rng(0)
    diffs = rng.normal(size=(5, 16))
    aa = rng.normal(size=(5, 16))
    assert supporting_stats(_STEPS, diffs, aa, (5, 5), (5, 5)) is not None
