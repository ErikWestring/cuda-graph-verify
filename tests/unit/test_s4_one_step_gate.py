import re
from dataclasses import replace
from typing import cast

import pytest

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

_SPEC = RunSpec(
    TINY_MODEL,
    OptimSpec(lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=1.0),
    0.3,
    5,
    5,
    5,
)
_SEEDS = SeedPlan(probe=range(100, 101))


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


class _OneMomentOff(_Broken):
    """The CPU eager lane with one AdamW moment wrong after the step."""

    def __init__(self, inner: TrainerBackend, field: str) -> None:
        super().__init__(inner)
        self._field = field

    def step_from(self, state: TrainState) -> StepProbe:
        p = self._inner.step_from(state)
        moments = dict(getattr(p, self._field))
        first = next(iter(moments))
        moments[first] = moments[first] + 1e-2
        return replace(p, **{self._field: moments})


@pytest.mark.parametrize(("field", "prefix"), [("m_after", "adam_m."), ("v_after", "adam_v.")])
def test_a_wrong_optimizer_state_fails_and_is_named(field: str, prefix: str) -> None:
    cpu = EagerBackend(BackendName.CPU, _SPEC, _SEEDS.split)
    lane = BackendName.CUDAGRAPH
    ctx = _ctx({BackendName.CPU: cpu, lane: _as_backend(_OneMomentOff(cpu, field))})
    (v,) = run_s4(ctx, (lane,))
    assert v.verdict is Verdict.FAIL
    assert prefix in v.reason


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

    def __init__(self, inner: TrainerBackend, name: BackendName, grads_measured: bool) -> None:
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
    ctx = _ctx({BackendName.CPU: cpu, lane: _as_backend(_BadGrads(cpu, lane, False))})
    (v,) = run_s4(ctx, (lane,))
    assert v.verdict is Verdict.PASS, v.reason
    assert "grad.* not graded" in v.reason


class _OneParamOff:
    """The CPU eager lane with one parameter wrong after the step, or one missing."""

    name = BackendName.CUDAGRAPH

    def __init__(self, inner: TrainerBackend, drop: bool) -> None:
        self._inner = inner
        self._drop = drop

    def capabilities(self) -> Capabilities:
        return self._inner.capabilities()

    def step_from(self, state: TrainState) -> StepProbe:
        p = self._inner.step_from(state)
        first = next(iter(p.params_after))
        params = dict(p.params_after)
        if self._drop:
            del params[first]
        else:
            params[first] = params[first] + 1e-2
        return StepProbe(p.loss, p.logits, p.grads, params, p.m_after, p.v_after)


def test_one_wrong_parameter_fails_and_is_named() -> None:
    cpu = EagerBackend(BackendName.CPU, _SPEC, _SEEDS.split)
    lane = BackendName.CUDAGRAPH
    ctx = _ctx({BackendName.CPU: cpu, lane: _as_backend(_OneParamOff(cpu, drop=False))})
    (v,) = run_s4(ctx, (lane,))
    assert v.verdict is Verdict.FAIL
    assert "param." in v.reason


def test_a_step_that_omits_a_parameter_raises_naming_it() -> None:
    cpu = EagerBackend(BackendName.CPU, _SPEC, _SEEDS.split)
    lane = BackendName.CUDAGRAPH
    ctx = _ctx({BackendName.CPU: cpu, lane: _as_backend(_OneParamOff(cpu, drop=True))})
    with pytest.raises(KeyError, match=r"param\."):
        run_s4(ctx, (lane,))


def test_a_measured_gradient_is_graded_on_the_vectorized_lane() -> None:
    cpu = EagerBackend(BackendName.CPU, _SPEC, _SEEDS.split)
    lane = BackendName.VECTORIZED
    ctx = _ctx({BackendName.CPU: cpu, lane: _as_backend(_BadGrads(cpu, lane, True))})
    (v,) = run_s4(ctx, (lane,))
    assert v.verdict is Verdict.FAIL
    assert "grad." in v.reason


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
