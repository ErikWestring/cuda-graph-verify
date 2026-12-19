import re
from dataclasses import replace
from typing import cast

import pytest
import torch

from cgeval.adapters.backends.eager import EagerBackend
from cgeval.adapters.backends.fp64_reference import Fp64Reference
from cgeval.app.eval_train import StageEvent, TrainContext
from cgeval.app.record import RunRecord
from cgeval.app.stages.s4_one_step import run_s4
from cgeval.core.env_rules import EnvPin
from cgeval.core.errors import CgevalError
from cgeval.core.ports import (
    BackendName,
    Capabilities,
    Role,
    StepProbe,
    TrainerBackend,
    TrainState,
)
from cgeval.core.spec import OptimSpec, RunSpec, SeedPlan
from cgeval.core.verdicts import Stage, Verdict
from tiny_model import TINY_MODEL

pytestmark = pytest.mark.e2e

_SPEC = RunSpec(
    TINY_MODEL,
    OptimSpec(lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=1.0),
    0.3,
    10,
    5,
    5,
)
_SEEDS = SeedPlan(probe=range(100, 102))


class _Sink:
    def on_event(self, event: StageEvent) -> None:
        pass


class _Broken:
    """The CPU eager lane with its post-step parameters nudged: a wrong optimizer step."""

    name = BackendName.CUDAGRAPH

    def __init__(self, inner: TrainerBackend) -> None:
        self._inner = inner

    def capabilities(self) -> Capabilities:
        return self._inner.capabilities()

    def step_from(self, state: TrainState) -> StepProbe:
        p = self._inner.step_from(state)
        shifted = {k: v + 1e-3 for k, v in p.params_after.items()}
        return StepProbe(p.loss, p.logits, p.grads, shifted, p.m_after, p.v_after)


class _UnderTest(_Broken):
    """The same broken step, declared as a lane under test and so never a reference."""

    def capabilities(self) -> Capabilities:
        return replace(super().capabilities(), role=Role.UNDER_TEST)


def _as_backend(double: object) -> TrainerBackend:
    """A test double that implements only the methods S4 calls, typed as a backend."""
    return cast(TrainerBackend, double)


def _ctx(backends: dict[BackendName, TrainerBackend]) -> TrainContext:
    return TrainContext(
        spec=_SPEC,
        seeds=_SEEDS,
        backends=backends,
        record=RunRecord(),
        progress=_Sink(),
        persist=lambda rec: None,
        env_pin=EnvPin(torch_version="2.0", driver_major_min=500),
        clocks_locked=False,
        step_reference=Fp64Reference(_SPEC, _SEEDS.split),
    )


def test_the_reference_lane_passes_against_itself() -> None:
    cpu = EagerBackend(BackendName.CPU, _SPEC, _SEEDS.split)
    (v,) = run_s4(_ctx({BackendName.CPU: cpu}), (BackendName.CPU,))
    assert v.stage is Stage.S4_ONE_STEP_FP64
    assert v.verdict is Verdict.PASS, v.reason


class _BadGrads:
    """The CPU eager lane reporting wrong gradients under another lane's name."""

    def __init__(self, inner: TrainerBackend, name: BackendName, *, grads_measured: bool) -> None:
        self._inner = inner
        self.name = name
        self._grads_measured = grads_measured

    def capabilities(self) -> Capabilities:
        return replace(self._inner.capabilities(), grads_measured=self._grads_measured)

    def step_from(self, state: TrainState) -> StepProbe:
        p = self._inner.step_from(state)
        grads = {k: v * 2.0 for k, v in p.grads.items()}
        return StepProbe(p.loss, p.logits, grads, p.params_after, p.m_after, p.v_after)


def test_a_reconstructed_gradient_is_not_graded_on_a_cudagraph_lane() -> None:
    cpu = EagerBackend(BackendName.CPU, _SPEC, _SEEDS.split)
    lane = BackendName.CUDAGRAPH
    bad = _BadGrads(cpu, lane, grads_measured=False)
    ctx = _ctx({BackendName.CPU: cpu, lane: _as_backend(bad)})
    (v,) = run_s4(ctx, (lane,))
    assert v.verdict is Verdict.PASS, v.reason
    assert "grad.* not graded" in v.reason


def test_a_measured_gradient_is_graded_on_the_vectorized_lane() -> None:
    cpu = EagerBackend(BackendName.CPU, _SPEC, _SEEDS.split)
    lane = BackendName.VECTORIZED
    bad = _BadGrads(cpu, lane, grads_measured=True)
    ctx = _ctx({BackendName.CPU: cpu, lane: _as_backend(bad)})
    (v,) = run_s4(ctx, (lane,))
    assert v.verdict is Verdict.FAIL
    assert "grad." in v.reason


def test_a_broken_trainer_under_test_does_not_fail_the_reference() -> None:
    cpu = EagerBackend(BackendName.CPU, _SPEC, _SEEDS.split)
    lane = BackendName.CUDAGRAPH
    ctx = _ctx({BackendName.CPU: cpu, lane: _as_backend(_UnderTest(cpu))})
    (v,) = run_s4(ctx, (BackendName.CPU,))
    assert v.verdict is Verdict.PASS, v.reason
    assert f"not blamed on this trainer (see partner role): {lane.value}" in v.reason
    key = f"pair_vs_{lane.value}_err_over_bound"
    assert v.measured[key] > 1.0
    assert key not in v.thresholds


class _Characterised(_Broken):
    """The same broken step, declared as a lane that is measured and never graded."""

    name = BackendName.CUDAGRAPH_TF32

    def capabilities(self) -> Capabilities:
        return replace(super().capabilities(), role=Role.CHARACTERISED)


def test_a_characterised_partner_does_not_fail_a_trainer_under_test() -> None:
    cpu = EagerBackend(BackendName.CPU, _SPEC, _SEEDS.split)
    lane, other = BackendName.CUDAGRAPH, BackendName.CUDAGRAPH_TF32
    under_test = _BadGrads(cpu, lane, grads_measured=False)
    ctx = _ctx(
        {
            BackendName.CPU: cpu,
            lane: _as_backend(under_test),
            other: _as_backend(_Characterised(cpu)),
        }
    )
    (v,) = run_s4(ctx, (lane,))
    assert v.verdict is Verdict.PASS, v.reason
    assert v.measured[f"pair_vs_{other.value}_err_over_bound"] > 1.0
    assert f"pair_vs_{other.value}_err_over_bound" not in v.thresholds


def test_a_lane_with_a_wrong_step_fails() -> None:
    cpu = EagerBackend(BackendName.CPU, _SPEC, _SEEDS.split)
    ctx = _ctx({BackendName.CPU: cpu, BackendName.CUDAGRAPH: _as_backend(_Broken(cpu))})
    (v,) = run_s4(ctx, (BackendName.CUDAGRAPH,))
    assert v.verdict is Verdict.FAIL
    pattern = r"exceed the arbiter bound, first fp64 param\.\S+ at step \d+, seed \d+"
    assert re.search(pattern, v.reason)


def test_a_run_without_the_fp64_stepper_is_refused_not_graded() -> None:
    cpu = EagerBackend(BackendName.CPU, _SPEC, _SEEDS.split)
    ctx = replace(_ctx({BackendName.CPU: cpu}), step_reference=None)
    with pytest.raises(CgevalError, match="step_reference"):
        run_s4(ctx, (BackendName.CPU,))


def test_a_run_with_no_reference_lane_is_refused_not_graded_against_itself() -> None:
    cpu = EagerBackend(BackendName.CPU, _SPEC, _SEEDS.split)
    lane = _as_backend(_UnderTest(cpu))
    with pytest.raises(CgevalError, match="reference backend"):
        run_s4(_ctx({BackendName.CUDAGRAPH: lane}), (BackendName.CUDAGRAPH,))


def test_the_reference_is_found_after_a_lane_that_is_not_one() -> None:
    cpu = EagerBackend(BackendName.CPU, _SPEC, _SEEDS.split)
    lane = _as_backend(_UnderTest(cpu))
    ctx = _ctx({BackendName.CUDAGRAPH: lane, BackendName.CPU: cpu})  # the lane comes first
    (v,) = run_s4(ctx, (BackendName.CUDAGRAPH,))
    assert v.verdict is Verdict.FAIL


class _Unrepeatable(_Broken):
    """A step that writes into one reused buffer and never gives the same bits twice."""

    def __init__(self, inner: TrainerBackend) -> None:
        super().__init__(inner)
        self._calls = 0
        self._buffer: torch.Tensor | None = None

    def step_from(self, state: TrainState) -> StepProbe:
        p = self._inner.step_from(state)
        self._calls += 1
        if self._buffer is None:
            self._buffer = p.logits.clone()
        self._buffer.copy_(p.logits * (1 + 1e-6 * (self._calls % 2)))
        return StepProbe(p.loss, self._buffer, p.grads, p.params_after, p.m_after, p.v_after)


def test_a_step_that_does_not_repeat_fails_even_when_it_reuses_its_buffer() -> None:
    cpu = EagerBackend(BackendName.CPU, _SPEC, _SEEDS.split)
    lane = BackendName.CUDAGRAPH
    ctx = _ctx({BackendName.CPU: cpu, lane: _as_backend(_Unrepeatable(cpu))})
    (v,) = run_s4(ctx, (lane,))
    assert v.verdict is Verdict.FAIL
    assert v.reason.startswith("step_from is not deterministic, first logits at step 1")
    assert v.measured["unrepeated_steps"] > 0
