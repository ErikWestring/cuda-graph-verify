from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import pytest
import torch

from cgeval.app.api import NANDA_SPEC
from cgeval.app.eval_train import StageEvent, TrainContext
from cgeval.app.record import ArtefactKey, RunRecord
from cgeval.app.stages.s1_calibrate import run_s1
from cgeval.core.arithmetic import ArithmeticKey, Device, Impl, MatmulPrecision
from cgeval.core.calibration import Calibration
from cgeval.core.env_rules import EnvPin
from cgeval.core.errors import CgevalError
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
from cgeval.core.verdicts import Stage, Verdict

_SPEC = RunSpec(
    NANDA_SPEC.model,
    OptimSpec(lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=1.0),
    0.3,
    20,
    10,
    10,
)
_KEY = ArithmeticKey(Impl.ORACLE, Device.CPU, MatmulPrecision.FP32)
_ONSETS = [100 * (i + 1) for i in range(len(SeedPlan().training))]


def _state() -> TrainState:
    zero = {"w": torch.zeros(2)}
    return TrainState(zero, dict(zero), dict(zero), step=10)


@dataclass
class _Fake:
    name: BackendName
    onsets: list[int]
    wobble: float = 0.0
    role: Role = Role.REFERENCE
    calls: list[int] = field(default_factory=list[int])

    def capabilities(self) -> Capabilities:
        on_gpu = self.name is BackendName.EAGER_GPU  # the fake's device follows the lane it plays
        key = replace(_KEY, device=Device.CUDA if on_gpu else Device.CPU)
        return Capabilities(key, self.role, 1, None)

    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:
        n = len(seeds)
        values = np.full((n, 2, len(MetricName)), 1.0 + self.wobble, dtype=np.float32)
        phases = np.full((n, len(Phase)), -1, dtype=np.int64)
        phases[:, Phase.GROKKED] = self.onsets[:n]
        return RunResult(
            backend=self.name,
            key=_KEY,
            spec_digest=_SPEC.digest(),
            seeds=tuple(seeds),
            metrics=MetricWindow(tuple(seeds), np.array([0, 10], dtype=np.int64), values),
            final_states={s: _state() for s in seeds},
            phases=phases,
            wall_s=0.0,
        )

    def step_from(self, state: TrainState) -> StepProbe:
        raise NotImplementedError


class _Sink:
    def on_event(self, event: StageEvent) -> None:
        pass


def _ctx(backends: dict[BackendName, _Fake]) -> TrainContext:
    return TrainContext(
        spec=_SPEC,
        seeds=SeedPlan(),
        backends=backends,
        record=RunRecord(),
        progress=_Sink(),
        persist=lambda rec: None,
        env_pin=EnvPin(torch_version="2.0", driver_major_min=500),
        clocks_locked=False,
    )


def test_repeatable_cpu_and_spread_onsets_pass_and_publish_calibration() -> None:
    cpu = _Fake(BackendName.CPU, _ONSETS)
    gpu = _Fake(BackendName.EAGER_GPU, [o + (1, 3, -1, 5, 2)[i % 5] for i, o in enumerate(_ONSETS)])
    ctx = _ctx({BackendName.CPU: cpu, BackendName.EAGER_GPU: gpu})
    (verdict,) = run_s1(ctx, ())
    assert verdict.stage is Stage.S1_AA_CALIBRATE
    assert verdict.verdict is Verdict.PASS
    calibration = ctx.record.get(ArtefactKey.CALIBRATION, Calibration)
    assert calibration.n_onset_pairs == len(_ONSETS)
    assert calibration.aa_onset_loa is not None


def test_identical_onsets_pass_the_rerun_check() -> None:
    onsets = _ONSETS
    ctx = _ctx(
        {
            BackendName.CPU: _Fake(BackendName.CPU, onsets),
            BackendName.EAGER_GPU: _Fake(BackendName.EAGER_GPU, onsets),
        }
    )
    (verdict,) = run_s1(ctx, ())
    assert verdict.verdict is Verdict.PASS


def test_cpu_only_train_passes_on_the_rerun_alone() -> None:
    ctx = _ctx({BackendName.CPU: _Fake(BackendName.CPU, _ONSETS)})
    (verdict,) = run_s1(ctx, ())
    assert verdict.verdict is Verdict.PASS
    assert ctx.record.get(ArtefactKey.CALIBRATION, Calibration).aa_onset_loa is None


@dataclass
class _Unrepeatable(_Fake):
    """A CPU oracle whose second run differs from its first."""

    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:
        result = super().train(seeds, sink)
        self.wobble += 1e-3
        return result


def test_a_cpu_rerun_that_differs_fails() -> None:
    ctx = _ctx({BackendName.CPU: _Unrepeatable(BackendName.CPU, _ONSETS)})
    (verdict,) = run_s1(ctx, ())
    assert verdict.verdict is Verdict.FAIL
    assert ctx.record.get(ArtefactKey.CALIBRATION, Calibration).cpu_rerun_max_ulp > 0


def test_missing_cpu_backend_raises() -> None:
    ctx = _ctx({BackendName.EAGER_GPU: _Fake(BackendName.EAGER_GPU, _ONSETS)})
    with pytest.raises(CgevalError, match="reference trainer on cpu"):
        _ = run_s1(ctx, ())
