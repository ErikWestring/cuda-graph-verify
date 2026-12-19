from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
import torch

from cgeval.app.api import NANDA_SPEC
from cgeval.app.eval_train import StageEvent, TrainContext
from cgeval.app.record import RunRecord
from cgeval.app.stages.s3_bit_exact import run_s3
from cgeval.core._src_thresholds import CANARY_SEED
from cgeval.core.arithmetic import ArithmeticKey, Device, Impl, MatmulPrecision
from cgeval.core.env_rules import EnvPin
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
    TrainerBackend,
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
_KEY = ArithmeticKey(Impl.FASTMATH, Device.CUDA, MatmulPrecision.FP32)
_OTHER = ArithmeticKey(Impl.ORACLE, Device.CPU, MatmulPrecision.FP32)


def _state() -> TrainState:
    zero = {"w": torch.zeros(2)}
    return TrainState(zero, dict(zero), dict(zero), step=10)


@dataclass
class _Fake:
    name: BackendName
    role: Role
    value: float = 1.0
    key: ArithmeticKey = _KEY

    def capabilities(self) -> Capabilities:
        return Capabilities(self.key, self.role, 1, None)

    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:
        n = len(seeds)
        values = np.full((n, 2, len(MetricName)), self.value, dtype=np.float32)
        return RunResult(
            backend=self.name,
            key=self.key,
            spec_digest=_SPEC.digest(),
            seeds=tuple(seeds),
            metrics=MetricWindow(tuple(seeds), np.array([0, 10], dtype=np.int64), values),
            final_states={s: _state() for s in seeds},
            phases=np.full((n, len(Phase)), -1, dtype=np.int64),
            wall_s=0.0,
        )

    def step_from(self, state: TrainState) -> StepProbe:
        raise NotImplementedError


class _Sink:
    def on_event(self, event: StageEvent) -> None:
        pass


def _ctx(backends: dict[BackendName, _Fake]) -> TrainContext:
    typed: dict[BackendName, TrainerBackend] = dict(backends)
    return TrainContext(
        spec=_SPEC,
        seeds=SeedPlan(),
        backends=typed,
        record=RunRecord(),
        progress=_Sink(),
        persist=lambda rec: None,
        env_pin=EnvPin(torch_version="2.0", driver_major_min=500),
        clocks_locked=False,
    )


def test_same_key_pair_that_matches_passes() -> None:
    ctx = _ctx(
        {
            BackendName.EAGER_GPU: _Fake(BackendName.EAGER_GPU, Role.REFERENCE),
            BackendName.CUDAGRAPH: _Fake(BackendName.CUDAGRAPH, Role.UNDER_TEST),
        }
    )
    (v,) = run_s3(ctx, (BackendName.CUDAGRAPH,))
    assert v.stage is Stage.S3_BIT_EXACT
    assert v.verdict is Verdict.PASS


def test_same_key_pair_that_differs_by_one_ulp_fails() -> None:
    off = float(np.nextafter(np.float32(1.0), np.float32(2.0)))
    ctx = _ctx(
        {
            BackendName.EAGER_GPU: _Fake(BackendName.EAGER_GPU, Role.REFERENCE),
            BackendName.CUDAGRAPH: _Fake(BackendName.CUDAGRAPH, Role.UNDER_TEST, value=off),
        }
    )
    (v,) = run_s3(ctx, (BackendName.CUDAGRAPH,))
    assert v.verdict is Verdict.FAIL
    assert v.measured["max_ulp"] == 1.0


class _Coupled(_Fake):
    """A lane where swapping one seed in the batch changes the other seeds' metrics."""

    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:
        run = super().train(seeds, sink)
        if CANARY_SEED in seeds:
            run.metrics.values[:, :, MetricName.TRAIN_LOSS] += 1.0
        return run


class _Noisy(_Fake):
    """A lane whose batched run differs numerically from singleton runs but stays independent."""

    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:
        run = super().train(seeds, sink)
        if len(seeds) > 1:
            run.metrics.values[:, :, MetricName.TOTAL_PARAM_NORM] += 1.0
        return run


def test_a_lane_whose_canary_swap_moves_other_seeds_fails() -> None:
    lane = _Coupled(BackendName.CUDAGRAPH, Role.UNDER_TEST)
    (v,) = run_s3(_ctx({BackendName.CUDAGRAPH: lane}), (BackendName.CUDAGRAPH,))
    assert v.verdict is Verdict.FAIL
    assert v.measured["max_ulp"] == 0.0
    assert v.measured["lane_coupling"] == 1.0


def test_batched_numeric_noise_with_independent_lanes_is_a_warning_not_a_failure() -> None:
    lane = _Noisy(BackendName.CUDAGRAPH, Role.UNDER_TEST)
    (v,) = run_s3(_ctx({BackendName.CUDAGRAPH: lane}), (BackendName.CUDAGRAPH,))
    assert v.verdict is Verdict.PASS
    assert "WARN" in v.reason


def test_a_lane_without_a_partner_is_rerun_against_itself() -> None:
    ctx = _ctx(
        {
            BackendName.CPU: _Fake(BackendName.CPU, Role.REFERENCE, key=_OTHER),
            BackendName.CUDAGRAPH: _Fake(BackendName.CUDAGRAPH, Role.UNDER_TEST),
        }
    )
    (v,) = run_s3(ctx, (BackendName.CPU,))
    assert v.verdict is Verdict.PASS
    assert "cpu vs own rerun: max ULP 0" in v.reason
    rerun, other = v.parity_cells
    assert rerun.is_rerun and rerun.check is not None and rerun.check.max_ulp == 0
    assert other.against is BackendName.CUDAGRAPH and other.check is None  # not owed


class _Flaky(_Fake):
    """A lane whose second run differs by one ULP in one weight: nondeterministic."""

    runs: int = 0

    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:
        run = super().train(seeds, sink)
        self.runs += 1
        if self.runs > 1:
            # A new tensor: the fake's moments share the params' tensor object.
            params = cast(dict[str, torch.Tensor], run.final_states[seeds[0]].params)
            params["w"] = torch.tensor([0.0, np.nextafter(np.float32(0), 1)])
        return run


def test_a_lane_with_a_matching_partner_is_still_rerun_and_fails_when_it_cannot_repeat() -> None:
    ctx = _ctx(
        {
            BackendName.EAGER_GPU: _Fake(BackendName.EAGER_GPU, Role.REFERENCE),
            BackendName.CUDAGRAPH: _Flaky(BackendName.CUDAGRAPH, Role.UNDER_TEST),
        }
    )
    (v,) = run_s3(ctx, (BackendName.CUDAGRAPH,))
    assert v.verdict is Verdict.FAIL
    rerun, partner = v.parity_cells
    assert rerun.check is not None and partner.check is not None
    assert (rerun.check.metrics_max_ulp, rerun.check.weights_max_ulp) == (0, 1)
    assert rerun.check.optimizer_max_ulp == 0
    seed = ctx.seeds.probe[0]
    assert rerun.check.first_difference == f"step 10 in seed {seed} params.w"
    assert partner.check.max_ulp == 0
    assert f"first difference vs own rerun at step 10 in seed {seed} params.w" in v.reason


def test_a_reference_is_not_failed_by_a_differing_trainer_under_test() -> None:
    off = float(np.nextafter(np.float32(1.0), np.float32(2.0)))
    ctx = _ctx(
        {
            BackendName.EAGER_GPU: _Fake(BackendName.EAGER_GPU, Role.REFERENCE),
            BackendName.CUDAGRAPH: _Fake(BackendName.CUDAGRAPH, Role.UNDER_TEST, value=off),
        }
    )
    (v,) = run_s3(ctx, (BackendName.EAGER_GPU,))
    assert v.verdict is Verdict.PASS, v.reason
    assert v.measured["max_ulp"] == 0
    assert (
        f"not blamed on this trainer (see partner role): {BackendName.CUDAGRAPH.value}" in v.reason
    )
    assert any(c.check and c.check.max_ulp for c in v.parity_cells)  # the matrix still shows it
