import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch

from cgeval.app import api
from cgeval.app.api import NANDA_SPEC
from cgeval.app.full_run import FullRunComparison, compare_full_run
from cgeval.core.arithmetic import ArithmeticKey, Device, Impl, MatmulPrecision
from cgeval.core.metrics import MetricName
from cgeval.core.phase_fsm import Phase
from cgeval.core.ports import (
    BackendName,
    Capabilities,
    MetricSink,
    MetricWindow,
    Role,
    RunResult,
    StepProbe,
    TrainState,
)
from cgeval.core.spec import OptimSpec, RunSpec, SeedPlan

_SPEC = RunSpec(
    NANDA_SPEC.model,
    OptimSpec(lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=1.0),
    0.3,
    100,
    10,
    10,
)
_GPU_KEY = ArithmeticKey(Impl.ORACLE, Device.CUDA, MatmulPrecision.FP32)
_FAST_KEY = ArithmeticKey(Impl.FASTMATH, Device.CUDA, MatmulPrecision.FP32)
_N = 16
_ROWS = 11
_BASE = np.random.default_rng(7).normal(1.0, 0.1, (_N, _ROWS, len(MetricName))).astype(np.float32)
_GROK = 100 + np.arange(_N)


def _lane_values(shift: dict[MetricName, float]) -> np.ndarray:
    """The baseline with a per-seed alternating +-1e-4 wobble, plus a shift on the final row."""
    values = _BASE.copy()
    sign = np.where(np.arange(_N) % 2 == 0, 1.0, -1.0).astype(np.float32)
    values[:, -1, :] += (1e-4 * sign)[:, None]
    for metric, delta in shift.items():
        values[:, -1, metric] += np.float32(delta)
    return values


def _state() -> TrainState:
    zero = {"w": torch.zeros(2)}
    return TrainState(zero, dict(zero), dict(zero), step=10)


@dataclass
class _Fake:
    name: BackendName
    key: ArithmeticKey
    values: np.ndarray

    def capabilities(self) -> Capabilities:
        return Capabilities(self.key, Role.REFERENCE, 1, None)

    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:
        phases = np.full((_N, len(Phase)), -1, dtype=np.int64)
        phases[:, Phase.GROKKED] = _GROK
        return RunResult(
            backend=self.name,
            key=self.key,
            spec_digest=_SPEC.digest(),
            seeds=tuple(seeds),
            metrics=MetricWindow(tuple(seeds), np.arange(_ROWS, dtype=np.int64) * 10, self.values),
            final_states={s: _state() for s in seeds},
            phases=phases,
            wall_s=0.0,
        )

    def step_from(self, state: TrainState) -> StepProbe:
        raise NotImplementedError


def _compare(lane: _Fake) -> FullRunComparison:
    baseline = _Fake(BackendName.EAGER_GPU, _GPU_KEY, _BASE)
    return compare_full_run(lane, baseline, SeedPlan().training, _SPEC.metrics_every_steps)


def _drifted(shift: dict[MetricName, float]) -> FullRunComparison:
    return _compare(_Fake(BackendName.CUDAGRAPH, _FAST_KEY, _lane_values(shift)))


@pytest.mark.parametrize(
    "shift",
    [{}, {MetricName.TEST_LOSS: 0.05}, {MetricName.TEST_ACC: 0.05}, {MetricName.TRAIN_LOSS: 0.5}],
)
def test_a_full_run_is_described_with_no_grade(shift: dict[MetricName, float]) -> None:
    summary = _drifted(shift).summary
    assert not re.search(r"DRIFT|\bok\b|PASS|FAIL", summary), summary
    assert "train_loss" not in summary


def test_a_one_sided_shift_shows_as_a_mean_difference() -> None:
    result = _drifted({MetricName.TEST_LOSS: 0.05})
    assert "test_loss +0.05" in result.summary
    assert result.measured["mean_diff_test_loss"] == pytest.approx(0.05, abs=1e-3)


def test_the_description_says_how_many_seeds_grokked_and_leaves_the_call_to_the_user() -> None:
    summary = _drifted({}).summary
    assert re.search(r"cudagraph: \d+ of \d+ seeds memorized.*, \d+ of \d+ seeds grokked", summary)
    assert re.search(r"eager_gpu: \d+ of \d+ seeds memorized.*, \d+ of \d+ seeds grokked", summary)
    assert summary.endswith("the call is yours")


def test_the_description_gives_the_baseline_seed_spread_as_a_ruler() -> None:
    result = _drifted({MetricName.TEST_LOSS: 0.05})
    assert re.search(r"test_loss: cudagraph median \S+, eager_gpu seeds \S+ to \S+", result.summary)
    lo, hi = result.measured["baseline_min_test_loss"], result.measured["baseline_max_test_loss"]
    assert lo <= hi
    assert result.measured["lane_median_test_loss"] > lo


def test_a_trainer_whose_loss_went_non_finite_is_described_as_diverged() -> None:
    values = _lane_values({})
    values[3, -1, MetricName.TEST_LOSS] = np.nan
    result = _compare(_Fake(BackendName.CUDAGRAPH, _FAST_KEY, values))
    assert result.summary.startswith("diverged")


def test_a_same_key_trainer_reports_its_max_ulp_against_the_baseline() -> None:
    ok = _compare(_Fake(BackendName.CUDAGRAPH, _GPU_KEY, _BASE.copy()))
    assert ok.measured["max_ulp"] == 0
    bad = _compare(_Fake(BackendName.CUDAGRAPH, _GPU_KEY, _lane_values({})))
    assert bad.measured["max_ulp"] > 0


def test_the_command_compares_each_cuda_trainer_and_writes_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fakes = {
        BackendName.EAGER_GPU: _Fake(BackendName.EAGER_GPU, _GPU_KEY, _BASE),
        BackendName.CUDAGRAPH: _Fake(BackendName.CUDAGRAPH, _GPU_KEY, _BASE.copy()),
    }

    def _no_device(_index: int) -> None:
        pass

    def _build(name: BackendName, *_args: object) -> _Fake:
        return fakes[name]

    def _names() -> tuple[BackendName, ...]:
        return tuple(fakes)

    monkeypatch.setattr(api, "_gpu_index", int)  # int() is 0
    monkeypatch.setattr(torch.cuda, "set_device", _no_device)
    monkeypatch.setattr(api, "pin_determinism", dict)  # does nothing
    monkeypatch.setattr(api, "implemented_backends", _names)
    monkeypatch.setattr(api, "build_backend", _build)
    (row,) = api.compare_full_runs(tmp_path, _SPEC)
    assert row.trainer is BackendName.CUDAGRAPH and row.measured["max_ulp"] == 0
    assert "max ULP 0" in (tmp_path / "full_run.md").read_text()
