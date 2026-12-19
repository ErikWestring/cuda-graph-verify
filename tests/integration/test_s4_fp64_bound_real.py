"""S4 one-step fp64-bound check on the real CPU trainer: five probe-seed sets, five planted faults.

No fake trainer: the reference and the lane are real ``EagerBackend`` objects and the fp64 stepper
is the real ``Fp64Reference``. The failing cases run the lane's real ``step_from`` under one
planted fault (see ``real_faults``) or build it from a different optimizer spec, so the fp64
arbiter must see a step that is wrong. Oracle (``playbook_test_strategy.md`` Sec 3 step 5):
differential (lane vs reference vs fp64) and metamorphic (a changed step must fail the bound).
"""

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace

import pytest

from cgeval.adapters.backends.eager import EagerBackend
from cgeval.adapters.backends.fp64_reference import Fp64Reference
from cgeval.app.eval_train import StageEvent, TrainContext
from cgeval.app.record import RunRecord
from cgeval.app.stages.s4_one_step import run_s4
from cgeval.core.env_rules import EnvPin
from cgeval.core.ports import (
    BackendName,
    Capabilities,
    MetricSink,
    Role,
    RunResult,
    StepProbe,
    TrainState,
)
from cgeval.core.spec import OptimSpec, RunSpec, SeedPlan
from cgeval.core.verdicts import Stage, Verdict
from real_faults import optimizer_never_steps, optimizer_nudged, softmax_scaled
from tiny_model import TINY_MODEL

_OPTIM = OptimSpec(lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=1.0)
pytestmark = pytest.mark.e2e

_SPEC = RunSpec(TINY_MODEL, _OPTIM, 0.3, 10, 5, 5)
_SPLIT = 500
_LANE = BackendName.CUDAGRAPH


def _clean() -> AbstractContextManager[None]:
    return nullcontext()


class _Sink:
    def on_event(self, event: StageEvent) -> None:
        del event


class _Lane:
    """A real backend declared as a lane under test; its real ``step_from`` runs under a plant."""

    name = _LANE

    def __init__(
        self, inner: EagerBackend, plant: Callable[[], AbstractContextManager[None]]
    ) -> None:
        self._inner = inner
        self._plant = plant

    def capabilities(self) -> Capabilities:
        return replace(self._inner.capabilities(), role=Role.UNDER_TEST)

    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:
        return self._inner.train(seeds, sink)

    def step_from(self, state: TrainState) -> StepProbe:
        with self._plant():
            return self._inner.step_from(state)


def _s4(lane: _Lane, probe: range) -> tuple[Verdict, str]:
    seeds = SeedPlan(probe=probe)
    ctx = TrainContext(
        spec=_SPEC,
        seeds=seeds,
        backends={BackendName.CPU: EagerBackend(BackendName.CPU, _SPEC, _SPLIT), _LANE: lane},
        record=RunRecord(),
        progress=_Sink(),
        persist=lambda rec: None,
        env_pin=EnvPin(torch_version="2.0", driver_major_min=500),
        clocks_locked=False,
        step_reference=Fp64Reference(_SPEC, _SPLIT),
    )
    (v,) = run_s4(ctx, (_LANE,))
    assert v.stage is Stage.S4_ONE_STEP_FP64
    return v.verdict, v.reason


def _real_lane(plant: Callable[[], AbstractContextManager[None]], spec: RunSpec = _SPEC) -> _Lane:
    return _Lane(EagerBackend(BackendName.CPU, spec, _SPLIT), plant)


@pytest.mark.parametrize(
    "probe", [range(100, 102), range(102, 104), range(104, 106), range(100, 103), range(106, 108)]
)
def test_s4_bound_a_real_eager_step_is_within_the_fp64_bound_for_any_probe_seeds(
    probe: range,
) -> None:
    verdict, reason = _s4(_real_lane(_clean), probe)
    assert verdict is Verdict.PASS, reason


_FAULTS: dict[str, Callable[[], AbstractContextManager[None]]] = {
    "optimizer_nudge": lambda: optimizer_nudged(1e-4),
    "optimizer_never_steps": optimizer_never_steps,
    "softmax_scaled_1e-5": lambda: softmax_scaled(1e-5),
}


@pytest.mark.parametrize("fault", sorted(_FAULTS))
def test_s4_bound_a_planted_fault_in_the_real_step_fails_the_bound(fault: str) -> None:
    verdict, reason = _s4(_real_lane(_FAULTS[fault]), range(100, 102))
    assert verdict is Verdict.FAIL, reason


def test_s4_bound_a_softmax_fault_below_the_noise_floor_passes_unseen() -> None:
    """Measured on the tiny model: 2e-6 passes, 3e-6 and 1e-5 fail; the limit is stated."""
    verdict, reason = _s4(_real_lane(lambda: softmax_scaled(2e-6)), range(100, 102))
    assert verdict is Verdict.PASS, reason


@pytest.mark.parametrize(
    "change", [{"lr": 1.1e-3}, {"beta2": 0.95}, {"weight_decay": 0.5}], ids=str
)
def test_s4_bound_a_lane_built_from_another_optimizer_spec_fails_the_bound(
    change: dict[str, float],
) -> None:
    other = replace(_SPEC, optim=replace(_OPTIM, **change))
    verdict, reason = _s4(_real_lane(_clean, other), range(100, 102))
    assert verdict is Verdict.FAIL, reason
