from collections.abc import Sequence

import pytest

from cgeval.app.api import NANDA_SPEC
from cgeval.app.eval_train import StageEvent, TrainContext
from cgeval.app.record import ArtefactKey, RunRecord
from cgeval.app.report_builder import build_results
from cgeval.app.stages.s2_per_op import _margin_ratio, run_s2
from cgeval.core.arithmetic import ArithmeticKey, Device, Impl, MatmulPrecision
from cgeval.core.env_rules import EnvPin
from cgeval.core.numerics.op_checks import OpChecks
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

_SPEC = RunSpec(
    NANDA_SPEC.model,
    OptimSpec(lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=1.0),
    0.3,
    20,
    10,
    10,
)


class _Cpu:
    name = BackendName.CPU

    def capabilities(self) -> Capabilities:
        key = ArithmeticKey(Impl.FASTMATH, Device.CPU, MatmulPrecision.FP32)
        return Capabilities(key, Role.UNDER_TEST, 1, None)

    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:
        raise NotImplementedError

    def step_from(self, state: TrainState) -> StepProbe:
        raise NotImplementedError


class _Sink:
    def on_event(self, event: StageEvent) -> None:
        pass


def test_s2_passes_on_cpu_and_publishes_the_op_rows_once() -> None:
    ctx = TrainContext(
        spec=_SPEC,
        seeds=SeedPlan(),
        backends={BackendName.CPU: _Cpu()},
        record=RunRecord(),
        progress=_Sink(),
        persist=lambda rec: None,
        env_pin=EnvPin(torch_version="2.0", driver_major_min=500),
        clocks_locked=False,
    )
    (first,) = run_s2(ctx, (BackendName.CPU,))
    assert first.stage is Stage.S2_PER_OP
    assert first.verdict is Verdict.PASS
    kept = ctx.record.lane_artefacts(ArtefactKey.OP_CHECKS, OpChecks)
    assert kept[BackendName.CPU].device == "cpu"


def test_the_results_keep_one_op_check_entry_per_device_not_only_the_first_lane() -> None:
    record = RunRecord()
    for lane, device in (
        (BackendName.CPU, "cpu"),
        (BackendName.EAGER_GPU, "cuda"),
        (BackendName.CUDAGRAPH, "cuda"),
    ):
        record.put_lane(ArtefactKey.OP_CHECKS, lane, OpChecks(device=device, checks=()))
    assert [c.device for c in build_results(_SPEC, record).op_checks] == ["cpu", "cuda"]


def test_a_derived_margin_of_zero_is_refused_naming_the_op() -> None:
    assert _margin_ratio(2e-6, 1e-6, "matmul") == 2.0
    with pytest.raises(ValueError, match="op matmul: derived margin must be positive"):
        _ = _margin_ratio(1e-6, 0.0, "matmul")
