import numpy as np
import pytest

from cgeval.core.errors import MarginInputError
from cgeval.core.numerics.arbiter import fp64_arbiter, pair_arbiter

_WHERE = (1, 0, "w")


def _ref() -> np.ndarray:
    return np.linspace(0.1, 1.0, 16)


def _floor(ref: np.ndarray, k: float = 64.0) -> np.ndarray:
    return np.full(ref.shape, k * float(np.spacing(np.float32(np.abs(ref).max()))))


def test_pair_arbiter_passes_two_lanes_within_their_noise() -> None:
    ref = _ref()
    a = nxt = ref.astype(np.float32)
    b = np.nextafter(nxt, np.float32(2.0))
    check = pair_arbiter(where=_WHERE, lanes=(a, b), eager=a, ref64=ref, floor=_floor(ref))
    assert check.passed


def test_pair_arbiter_fails_when_lanes_disagree_beyond_noise() -> None:
    ref = _ref()
    a = ref.astype(np.float32)
    b = a.copy()
    b[3] += np.float32(0.5)
    check = pair_arbiter(where=_WHERE, lanes=(a, b), eager=a, ref64=ref, floor=_floor(ref))
    assert not check.passed


def _lanes_apart_by(ref: np.ndarray, floors: float) -> tuple[np.ndarray, np.ndarray]:
    """Two lanes each within one floor of fp64 on opposite sides, so they differ by ``floors``."""
    half = floors / 2.0 * float(_floor(ref)[0])
    return (ref + half).astype(np.float32), (ref - half).astype(np.float32)


def test_pair_bound_allows_two_floors_by_the_triangle_inequality() -> None:
    ref = _ref()
    a, b = _lanes_apart_by(ref, 1.8)  # each lane is 0.9 floor from fp64; correct code
    eager = ref.astype(np.float32)
    check = pair_arbiter(where=_WHERE, lanes=(a, b), eager=eager, ref64=ref, floor=_floor(ref))
    assert check.passed


def test_pair_bound_still_fails_beyond_two_floors() -> None:
    ref = _ref()
    a, b = _lanes_apart_by(ref, 2.5)
    eager = ref.astype(np.float32)
    check = pair_arbiter(where=_WHERE, lanes=(a, b), eager=eager, ref64=ref, floor=_floor(ref))
    assert not check.passed


def test_eager_exactly_right_still_passes_when_fast_is_one_ulp_off() -> None:
    ref = _ref()
    eager = ref.astype(np.float32)
    fast = np.nextafter(eager, np.float32(2.0))
    check = fp64_arbiter(where=_WHERE, fast=fast, eager=eager, ref64=ref, floor=_floor(ref))
    assert check.passed and check.slack_ulp32 == np.spacing(np.float32(1.0))


def test_fast_far_worse_than_twice_eager_fails() -> None:
    ref = _ref()
    eager = (ref + 1e-7).astype(np.float32)
    fast = (ref + 1e-4).astype(np.float32)
    assert not fp64_arbiter(
        where=_WHERE, fast=fast, eager=eager, ref64=ref, floor=_floor(ref)
    ).passed


def test_fast_equal_to_eager_passes() -> None:
    ref = _ref()
    eager = (ref + 1e-6).astype(np.float32)
    assert fp64_arbiter(where=_WHERE, fast=eager, eager=eager, ref64=ref, floor=_floor(ref)).passed


def test_a_bug_that_zeroes_small_elements_still_fails_at_the_tensor_scale_floor() -> None:
    ref = np.concatenate([np.full(8, 1.0), np.full(8, 1e-4)])
    eager = ref.astype(np.float32)
    fast = eager.copy()
    fast[8:] = 0.0  # error 1e-4 = about 840 ulps of the largest value, above the 64-ulp floor
    check = fp64_arbiter(where=_WHERE, fast=fast, eager=eager, ref64=ref, floor=_floor(ref))
    assert not check.passed and check.worst_ratio > 1.0


def test_a_difference_below_the_floor_is_rounding_noise_and_passes() -> None:
    ref = _ref()
    eager = ref.astype(np.float32)
    fast = eager + np.float32(10 * np.spacing(np.float32(1.0)))  # 10 ulps, floor is 64
    assert fp64_arbiter(where=_WHERE, fast=fast, eager=eager, ref64=ref, floor=_floor(ref)).passed


def test_a_zero_floor_is_refused() -> None:
    ref = _ref()
    with pytest.raises(MarginInputError, match="floor"):
        fp64_arbiter(
            where=_WHERE,
            fast=ref.astype(np.float32),
            eager=ref.astype(np.float32),
            ref64=ref,
            floor=np.zeros_like(ref),
        )


def test_shape_mismatch_and_nan_are_rejected() -> None:
    ref = _ref()
    x = ref.astype(np.float32)
    with pytest.raises(MarginInputError):
        fp64_arbiter(where=_WHERE, fast=x[:4], eager=x, ref64=ref, floor=_floor(ref))
    bad = x.copy()
    bad[0] = np.nan
    with pytest.raises(MarginInputError):
        fp64_arbiter(where=_WHERE, fast=bad, eager=x, ref64=ref, floor=_floor(ref))


def test_an_empty_tensor_is_refused_not_a_numpy_crash() -> None:
    empty32, empty64 = np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float64)
    with pytest.raises(MarginInputError, match="empty tensor"):
        fp64_arbiter(where=_WHERE, fast=empty32, eager=empty32, ref64=empty64, floor=empty64)
