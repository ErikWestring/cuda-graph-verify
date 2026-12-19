import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from cgeval.core.errors import MarginInputError
from cgeval.core.numerics.ulp import UlpHistogram, ulp_distance

_finite = hnp.arrays(
    np.float32,
    st.integers(1, 8),
    elements=st.floats(-(2.0**100), 2.0**100, width=32, allow_nan=False),
)


@given(_finite)
def test_distance_to_self_is_zero(a: np.ndarray) -> None:
    assert not ulp_distance(a, a).any()


@given(_finite, _finite)
def test_distance_is_symmetric(a: np.ndarray, b: np.ndarray) -> None:
    n = min(a.size, b.size)
    assert (ulp_distance(a[:n], b[:n]) == ulp_distance(b[:n], a[:n])).all()


@given(st.floats(2.0**-100, 2.0**100, width=32))
def test_adjacent_floats_are_one_ulp(x: float) -> None:
    a = np.array([x], dtype=np.float32)
    b = np.nextafter(a, np.float32(np.inf))
    assert ulp_distance(a, b)[0] == 1


def test_signed_zeros_are_equal() -> None:
    assert ulp_distance(np.array([0.0], np.float32), np.array([-0.0], np.float32))[0] == 0


def test_distance_across_zero_counts_both_sides() -> None:
    tiny = np.float32(np.finfo(np.float32).smallest_subnormal)
    assert ulp_distance(np.array([tiny]), np.array([-tiny]))[0] == 2


def test_nan_is_rejected() -> None:
    a = np.array([np.nan], np.float32)
    with pytest.raises(MarginInputError):
        ulp_distance(a, a)


def test_histogram_names_the_first_difference() -> None:
    a = np.zeros((2, 3), np.float32)
    b = a.copy()
    b[1, 2] = np.nextafter(np.float32(0), np.float32(1))
    hist = UlpHistogram.from_arrays(a, b, step=7, tensor="w_out")
    assert hist.max_ulp == 1 and hist.counts == {0: 5, 1: 1} and not hist.is_bitwise_equal
    assert hist.first is not None and hist.first.index == (1, 2) and hist.first.step == 7
