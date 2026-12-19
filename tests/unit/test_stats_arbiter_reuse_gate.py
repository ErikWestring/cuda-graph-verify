import json
from pathlib import Path

import numpy as np
import pytest

from cgeval.app.reuse import load_prior
from cgeval.core.errors import CgevalError, MarginInputError
from cgeval.core.numerics.arbiter import pair_arbiter
from cgeval.core.stats.intervals import Interval, IntervalMethod, bca_cluster
from cgeval.core.verdicts import Stage


def _f32(*values: float) -> np.ndarray:
    return np.array(values, dtype=np.float32)


def _pair(
    a: np.ndarray, b: np.ndarray, eager: np.ndarray, ref64: np.ndarray, floor: np.ndarray
) -> None:
    pair_arbiter(where=(1, 0, "t"), lanes=(a, b), eager=eager, ref64=ref64, floor=floor)


_R64 = np.array([1.0, 2.0])
_FLOOR = np.array([1e-3, 1e-3])


def test_pair_arbiter_refuses_a_shape_mismatch() -> None:
    with pytest.raises(MarginInputError, match="shape mismatch"):
        _pair(_f32(1.0), _f32(1.0, 2.0), _f32(1.0, 2.0), _R64, _FLOOR)


def test_pair_arbiter_refuses_empty_tensors() -> None:
    empty = np.array([], dtype=np.float32)
    with pytest.raises(MarginInputError, match="empty tensor"):
        _pair(empty, empty, empty, np.array([]), np.array([]))


def test_pair_arbiter_refuses_non_finite_lanes() -> None:
    with pytest.raises(MarginInputError, match="non-finite value in the pair"):
        _pair(_f32(1.0, np.nan), _f32(1.0, 2.0), _f32(1.0, 2.0), _R64, _FLOOR)


@pytest.mark.parametrize("eager", [_f32(1.0), _f32(1.0, np.inf)])
def test_pair_arbiter_refuses_a_bad_eager_reference(eager: np.ndarray) -> None:
    with pytest.raises(MarginInputError, match="bad eager reference"):
        _pair(_f32(1.0, 2.0), _f32(1.0, 2.0), eager, _R64, _FLOOR)


def test_interval_inside_is_true_only_for_an_enclosing_range() -> None:
    iv = Interval(lo=1.0, hi=2.0, level=0.95, method=IntervalMethod.T)
    assert iv.inside(0.0, 3.0)
    assert not iv.inside(1.5, 3.0)
    assert not iv.inside(0.0, 1.5)


def test_bca_of_identical_seeds_is_the_point_interval() -> None:
    iv = bca_cluster(np.full(5, 2.5), lambda x: float(np.mean(x)), 0.95, 1)
    assert (iv.lo, iv.hi, iv.method) == (2.5, 2.5, IntervalMethod.BCA_CLUSTER)


def test_the_reuse_loader_refuses_a_missing_results_file(tmp_path: Path) -> None:
    with pytest.raises(CgevalError, match="no prior results to reuse"):
        load_prior(tmp_path / "absent.json")


def test_load_prior_keeps_only_reusable_passes(tmp_path: Path) -> None:
    path = tmp_path / "results.json"
    verdicts = [
        {"stage": Stage.S3_BIT_EXACT.value, "verdict": "FAIL"},
        {"stage": 7, "verdict": "pass"},  # a stage that no longer exists
    ]
    path.write_text(json.dumps({"verdicts": verdicts, "op_checks": [], "calibration": None}))
    prior = load_prior(path)
    assert prior.verdicts == {}
    assert prior.op_checks == ()
    assert prior.calibration is None
