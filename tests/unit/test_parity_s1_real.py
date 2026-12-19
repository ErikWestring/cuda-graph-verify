"""S1 calibration on the real CPU trainer: five agreeing reruns, five planted irreproducibilities.

No fake trainer: the oracle is a real ``EagerBackend`` on the CPU running the source's training
code. S1 trains the probe seeds twice and demands bit equality. The failing cases make the second
run differ through one real fault (see ``real_faults``) or through another data split, so the
oracle is differential (a run against its rerun) and metamorphic (a changed input changes bits).
"""

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext

import pytest

from cgeval.adapters.backends.eager import EagerBackend
from cgeval.app.api import NANDA_SPEC
from cgeval.app.eval_train import StageEvent, TrainContext
from cgeval.app.record import ArtefactKey, RunRecord
from cgeval.app.stages.s1_calibrate import run_s1
from cgeval.core.calibration import Calibration
from cgeval.core.env_rules import EnvPin
from cgeval.core.ports import (
    BackendName,
    Capabilities,
    MetricSink,
    RunResult,
    StepProbe,
    TrainerBackend,
    TrainState,
)
from cgeval.core.spec import OptimSpec, RunSpec, SeedPlan
from cgeval.core.verdicts import Stage, Verdict
from real_faults import (
    init_seed_shifted,
    optimizer_nudged,
    optimizer_skips_one_step,
    softmax_scaled,
)

pytestmark = pytest.mark.e2e

_OPTIM = OptimSpec(lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=1.0)
_SPEC = RunSpec(NANDA_SPEC.model, _OPTIM, 0.3, 4, 2, 2)
_SPLIT = 500


class _Sink:
    def on_event(self, event: StageEvent) -> None:
        del event


class _TwoRuns:
    """A real backend whose first ``train`` is clean and whose second runs under a plant."""

    name = BackendName.CPU

    def __init__(
        self, first: TrainerBackend, second: TrainerBackend, plant: AbstractContextManager[None]
    ) -> None:
        self._first = first
        self._runs = [(first, nullcontext()), (second, plant)]

    def capabilities(self) -> Capabilities:
        return self._first.capabilities()

    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:
        backend, plant = self._runs.pop(0)
        with plant:
            return backend.train(seeds, sink)

    def step_from(self, state: TrainState) -> StepProbe:
        return self._runs[0][0].step_from(state)


def _real(split_seed: int = _SPLIT) -> EagerBackend:
    return EagerBackend(BackendName.CPU, _SPEC, split_seed)


def _s1(cpu: TrainerBackend, seeds: range) -> tuple[Verdict, float, Calibration]:
    ctx = TrainContext(
        spec=_SPEC,
        seeds=SeedPlan(probe=seeds),
        backends={BackendName.CPU: cpu},
        record=RunRecord(),
        progress=_Sink(),
        persist=lambda rec: None,
        env_pin=EnvPin(torch_version="2.0", driver_major_min=500),
        clocks_locked=False,
    )
    (v,) = run_s1(ctx, ())
    assert v.stage is Stage.S1_AA_CALIBRATE
    return (
        v.verdict,
        v.measured["cpu_rerun_max_ulp"],
        ctx.record.get(ArtefactKey.CALIBRATION, Calibration),
    )


@pytest.mark.parametrize("seeds", [range(100, 108), range(108, 116)])
def test_s1_parity_a_real_cpu_rerun_calibrates_to_zero_ulp_for_any_seed_set(seeds: range) -> None:
    verdict, max_ulp, calibration = _s1(_TwoRuns(_real(), _real(), nullcontext()), seeds)
    assert (verdict, max_ulp) == (Verdict.PASS, 0.0)
    assert calibration.n_probe_seeds == len(seeds)


_FAULTS: dict[str, Callable[[], AbstractContextManager[None]]] = {
    "optimizer_nudge": lambda: optimizer_nudged(1e-7),
    "optimizer_skips_a_step": optimizer_skips_one_step,
    "init_seed_shifted": init_seed_shifted,
    "softmax_scaled": softmax_scaled,
}


@pytest.mark.parametrize("fault", sorted(_FAULTS))
def test_s1_parity_a_planted_fault_in_the_rerun_fails_the_calibration(fault: str) -> None:
    verdict, max_ulp, _ = _s1(_TwoRuns(_real(), _real(), _FAULTS[fault]()), range(100, 108))
    assert verdict is Verdict.FAIL
    assert max_ulp > 0


def test_s1_parity_a_rerun_on_another_data_split_fails_the_calibration() -> None:
    verdict, max_ulp, _ = _s1(_TwoRuns(_real(), _real(501), nullcontext()), range(100, 108))
    assert verdict is Verdict.FAIL
    assert max_ulp > 0
