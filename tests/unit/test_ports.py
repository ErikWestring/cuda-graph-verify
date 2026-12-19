import dataclasses

import numpy as np
import pytest
import torch

from cgeval.core.arithmetic import ArithmeticKey, Device, Impl, MatmulPrecision
from cgeval.core.errors import CrossArithmeticError, MarginInputError
from cgeval.core.metrics import MetricName
from cgeval.core.ports import (
    BackendName,
    BitwisePair,
    MemorySink,
    MetricWindow,
    RunResult,
    TrainState,
)

_KEY = ArithmeticKey(Impl.ORACLE, Device.CPU, MatmulPrecision.FP32)


def _window(values: np.ndarray) -> MetricWindow:
    return MetricWindow((0,), np.array([0, 10, 20]), values)


def _state(param: float = 1.0, adam_v: float = 2.0) -> TrainState:
    return TrainState(
        params={"w": torch.full((4,), param)},
        adam_m={"w": torch.zeros(4)},
        adam_v={"w": torch.full((4,), adam_v)},
        step=30,
    )


def _result(
    values: np.ndarray,
    key: ArithmeticKey = _KEY,
    digest: str = "d",
    seeds: tuple[int, ...] = (0,),
    state: TrainState | None = None,
    steps: tuple[int, ...] = (0, 10, 20),
) -> RunResult:
    window = MetricWindow(seeds, np.array(steps), values)
    final = {seed: state or _state() for seed in seeds}
    return RunResult(
        BackendName.CPU, key, digest, seeds, window, final, np.zeros((len(seeds), 3), np.int64), 0.1
    )


def _zeros() -> np.ndarray:
    return np.zeros((1, 3, len(MetricName)), np.float32)


def test_equal_runs_are_bitwise_equal() -> None:
    hist = BitwisePair.of(_result(_zeros()), _result(_zeros())).compare()
    assert hist.is_bitwise_equal and hist.first is None


def test_first_difference_names_its_step() -> None:
    other = _zeros()
    other[0, 1, MetricName.TEST_LOSS] = 1.0
    hist = BitwisePair.of(_result(_zeros()), _result(other)).compare()
    assert not hist.is_bitwise_equal and hist.first is not None and hist.first.step == 10


def test_a_metric_difference_names_the_seed_and_metric_of_the_earliest_step() -> None:
    same = np.zeros((2, 3, len(MetricName)), np.float32)
    other = same.copy()
    other[0, 2, MetricName.TRAIN_LOSS] = 1.0
    other[1, 1, MetricName.TEST_LOSS] = 1.0
    pair = BitwisePair.of(_result(same, seeds=(3, 7)), _result(other, seeds=(3, 7)))
    first = pair.compare().first
    assert first is not None
    assert (first.step, first.tensor) == (10, "seed 7 metrics.TEST_LOSS")


def test_a_column_one_lane_declares_unrecorded_is_not_compared() -> None:
    values = _zeros()
    values[:, :, MetricName.GRAD_COS_SIM_MEM] = np.nan
    declared = frozenset({MetricName.GRAD_COS_SIM_MEM})
    window = MetricWindow((0,), np.array([0, 10, 20]), values, unrecorded=declared)
    left = dataclasses.replace(_result(values), metrics=window)
    hist = BitwisePair.of(left, _result(_zeros())).compare()
    assert hist.max_ulp == 0


def test_an_undeclared_all_nan_column_in_one_lane_is_not_skipped() -> None:
    """The NaN reaches the ULP compare, which raises; the stage runner grades that a FAIL."""
    values = _zeros()
    values[:, :, MetricName.GRAD_COS_SIM_MEM] = np.nan
    with pytest.raises(MarginInputError, match="non-finite"):
        BitwisePair.of(_result(values), _result(_zeros())).compare()


def test_a_declared_unrecorded_column_must_be_all_nan() -> None:
    with pytest.raises(ValueError, match="declared unrecorded"):
        MetricWindow(
            (0,), np.array([0, 10, 20]), _zeros(), unrecorded=frozenset({MetricName.TEST_LOSS})
        )


def test_different_keys_cannot_be_paired() -> None:
    tf32 = dataclasses.replace(_KEY, matmul=MatmulPrecision.TF32)
    with pytest.raises(CrossArithmeticError):
        BitwisePair.of(_result(_zeros()), _result(_zeros(), key=tf32))


def test_different_specs_cannot_be_paired() -> None:
    with pytest.raises(CrossArithmeticError):
        BitwisePair.of(_result(_zeros()), _result(_zeros(), digest="e"))


def test_different_seeds_cannot_be_paired() -> None:
    two = np.zeros((2, 3, len(MetricName)), np.float32)
    with pytest.raises(CrossArithmeticError, match="seeds"):
        BitwisePair.of(_result(_zeros()), _result(two, seeds=(0, 1)))


def test_different_step_grids_cannot_be_paired() -> None:
    with pytest.raises(CrossArithmeticError, match="step grids"):
        BitwisePair.of(_result(_zeros()), _result(_zeros(), steps=(0, 10, 30)))


def test_a_final_state_difference_the_metrics_hide_is_found_and_named() -> None:
    hist = BitwisePair.of(_result(_zeros()), _result(_zeros(), state=_state(adam_v=2.5))).compare()
    assert not hist.is_bitwise_equal
    assert hist.first is not None and hist.first.tensor == "seed 0 adam_v.w"


def test_a_parameter_difference_is_reported_before_a_moment_difference() -> None:
    other = _state(param=1.5, adam_v=2.5)
    hist = BitwisePair.of(_result(_zeros()), _result(_zeros(), state=other)).compare()
    assert hist.first is not None and hist.first.tensor == "seed 0 params.w"


def test_window_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError, match="shape"):
        _window(np.zeros((1, 3, 2), np.float32))


def test_memory_sink_keeps_windows() -> None:
    sink = MemorySink()
    sink.write(_window(_zeros()))
    sink.close()
    assert len(sink.windows) == 1
