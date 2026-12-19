"""S3 bit-exact parity on the real CPU trainer: five agreeing setups and five planted degradations.

No fake trainer: every lane is a real ``EagerBackend`` on the CPU running the source's training
code. The partner of the failing cases is the same real backend built from a degraded spec and
only renamed so S3 pairs it with the lane (``_Renamed`` forwards every call).
Oracle: a differential one, bit equality of a trusted run
against a rerun, and a metamorphic one, a changed input must change the bits.
"""

import re
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import replace

import pytest

from cgeval.adapters.backends.eager import EagerBackend
from cgeval.app.api import NANDA_SPEC
from cgeval.app.eval_train import StageEvent, TrainContext
from cgeval.app.record import RunRecord
from cgeval.app.stages.s3_bit_exact import run_s3
from cgeval.core.env_rules import EnvPin
from cgeval.core.errors import CrossArithmeticError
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
from cgeval.core.verdicts import Stage, StageVerdict, Verdict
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
_SEEDS = range(100, 108)
_PARTNER = BackendName.EAGER_FUSED  # only a label: the partner is a real CPU backend


class _Sink:
    def on_event(self, event: StageEvent) -> None:
        del event


class _Renamed:
    """A real backend under another lane name, so S3 treats it as a same-key partner."""

    def __init__(self, name: BackendName, inner: TrainerBackend) -> None:
        self.name = name
        self._inner = inner

    def capabilities(self) -> Capabilities:
        return self._inner.capabilities()

    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:
        return self._inner.train(seeds, sink)

    def step_from(self, state: TrainState) -> StepProbe:
        return self._inner.step_from(state)


def _real(spec: RunSpec = _SPEC, split_seed: int = _SPLIT) -> EagerBackend:
    return EagerBackend(BackendName.CPU, spec, split_seed)


def _with_optim(**change: float) -> RunSpec:
    return replace(_SPEC, optim=replace(_OPTIM, **change))


def _s3_verdict(
    partner: TrainerBackend | None, seeds: range = _SEEDS, spec: RunSpec = _SPEC
) -> StageVerdict:
    backends: dict[BackendName, TrainerBackend] = {BackendName.CPU: _real(spec)}
    if partner is not None:
        backends[_PARTNER] = partner
    ctx = TrainContext(
        spec=spec,
        seeds=SeedPlan(probe=seeds),
        backends=backends,
        record=RunRecord(),
        progress=_Sink(),
        persist=lambda rec: None,
        env_pin=EnvPin(torch_version="2.0", driver_major_min=500),
        clocks_locked=False,
    )
    (v,) = run_s3(ctx, (BackendName.CPU,))
    assert v.stage is Stage.S3_BIT_EXACT
    return v


def _s3(
    partner: TrainerBackend | None, seeds: range = _SEEDS, spec: RunSpec = _SPEC
) -> tuple[Verdict, float]:
    v = _s3_verdict(partner, seeds, spec)
    return v.verdict, v.measured["max_ulp"]


def test_s3_parity_a_failure_reason_names_the_step_seed_and_tensor() -> None:
    v = _s3_verdict(_Renamed(_PARTNER, _real(split_seed=501)))
    where = (
        rf"first difference vs {_PARTNER.value} at step \d+ in seed 10\d "
        r"(metrics|params|adam_[mv])\.\S+"
    )
    assert re.search(where, v.reason), v.reason


@pytest.mark.parametrize("seeds", [range(100, 108), range(108, 116)])
def test_s3_parity_a_real_cpu_rerun_is_bit_exact_for_any_seed_set(seeds: range) -> None:
    verdict, max_ulp = _s3(None, seeds)
    assert (verdict, max_ulp) == (Verdict.PASS, 0.0)


class _Degraded(_Renamed):
    """The partner is the real backend; its ``train`` runs under one planted degradation."""

    def __init__(self, inner: TrainerBackend, plant: Callable[[], AbstractContextManager[None]]):
        super().__init__(_PARTNER, inner)
        self._plant = plant

    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:
        with self._plant():
            return self._inner.train(seeds, sink)


_FAULTS: dict[str, Callable[[], AbstractContextManager[None]]] = {
    "optimizer_nudge": lambda: optimizer_nudged(1e-7),
    "optimizer_skips_a_step": optimizer_skips_one_step,
    "init_seed_shifted": init_seed_shifted,
    "softmax_scaled": softmax_scaled,
}


@pytest.mark.parametrize("fault", sorted(_FAULTS))
def test_s3_parity_a_planted_degradation_in_the_real_training_code_fails(fault: str) -> None:
    verdict, max_ulp = _s3(_Degraded(_real(), _FAULTS[fault]))
    assert verdict is Verdict.FAIL
    assert max_ulp > 0


def test_s3_parity_a_different_data_split_fails() -> None:
    verdict, max_ulp = _s3(_Renamed(_PARTNER, _real(split_seed=501)))
    assert verdict is Verdict.FAIL
    assert max_ulp > 0


@pytest.mark.parametrize("change", [{"lr": 1.000001e-3}, {"weight_decay": 0.99999}])
def test_s3_parity_a_partner_with_another_spec_is_refused_not_graded(
    change: dict[str, float],
) -> None:
    with pytest.raises(CrossArithmeticError):
        _s3(_Renamed(_PARTNER, _real(_with_optim(**change))))
