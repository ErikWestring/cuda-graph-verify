from collections.abc import Sequence
from dataclasses import dataclass, replace

import pytest

from cgeval.app.api import NANDA_SPEC
from cgeval.app.eval_train import EvalTrain, StageEvent, StageFn, TrainContext
from cgeval.app.record import RunRecord
from cgeval.core.arithmetic import ArithmeticKey, Device, Impl, MatmulPrecision
from cgeval.core.env_rules import EnvPin
from cgeval.core.errors import BackendError, CgevalError, MarginInputError
from cgeval.core.ports import (
    BackendName,
    Capabilities,
    MetricSink,
    Role,
    RunResult,
    StepProbe,
    TrainerBackend,
    TrainState,
)
from cgeval.core.spec import OptimSpec, RunSpec, SeedPlan
from cgeval.core.verdicts import Stage, StageVerdict, Verdict

_SPEC = RunSpec(
    NANDA_SPEC.model,
    OptimSpec(lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=1.0),
    0.3,
    20,
    10,
    10,
)


@dataclass
class _Fake:
    name: BackendName
    role: Role

    def capabilities(self) -> Capabilities:
        key = ArithmeticKey(Impl.FASTMATH, Device.CUDA, MatmulPrecision.FP32)
        return Capabilities(key, self.role, 1, None)

    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:
        raise NotImplementedError

    def step_from(self, state: TrainState) -> StepProbe:
        raise NotImplementedError


class _Sink:
    def __init__(self) -> None:
        self.events: list[StageEvent] = []

    def on_event(self, event: StageEvent) -> None:
        self.events.append(event)


def _row(stage: Stage, backend: BackendName | None, verdict: Verdict) -> StageVerdict:
    return StageVerdict(
        stage=stage,
        backend=backend,
        verdict=verdict,
        measured={"x": 1.0},
        thresholds={"x": 2.0},
        reason="r",
        duration_s=0.0,
    )


def _ctx(sink: _Sink, persisted: list[int]) -> TrainContext:
    backends: dict[BackendName, TrainerBackend] = {
        BackendName.EAGER_GPU: _Fake(BackendName.EAGER_GPU, Role.REFERENCE),
        BackendName.CUDAGRAPH: _Fake(BackendName.CUDAGRAPH, Role.UNDER_TEST),
    }
    return TrainContext(
        spec=_SPEC,
        seeds=SeedPlan(),
        backends=backends,
        record=RunRecord(),
        progress=sink,
        persist=lambda rec: persisted.append(len(rec.verdicts)),
        env_pin=EnvPin(torch_version="2.0", driver_major_min=500),
        clocks_locked=False,
    )


def _lane_fn(fail_stage: Stage | None = None, red_for: BackendName | None = None) -> StageFn:
    def fn(ctx: TrainContext, lanes: Sequence[BackendName]) -> list[StageVerdict]:
        stage = _current[0]
        if not lanes:
            return [_row(stage, None, Verdict.PASS)]
        if stage is fail_stage:
            raise BackendError("boom")
        v = Verdict.FAIL if lanes[0] is red_for else Verdict.PASS
        return [_row(stage, lanes[0], v)]

    return fn


_current: list[Stage] = [Stage.S0_PREFLIGHT]


def _stage_fns(fn: StageFn, stages: Sequence[Stage]) -> list[tuple[Stage, StageFn]]:
    def wrap(stage: Stage) -> StageFn:
        def inner(ctx: TrainContext, lanes: Sequence[BackendName]) -> list[StageVerdict]:
            _current[0] = stage
            return fn(ctx, lanes)

        return inner

    return [(s, wrap(s)) for s in stages]


def test_a_red_reference_skips_the_later_stages_of_its_lane_and_persists_each_stage() -> None:
    sink, persisted = _Sink(), list[int]()
    ctx = _ctx(sink, persisted)
    fns = _stage_fns(
        _lane_fn(red_for=BackendName.EAGER_GPU),
        [Stage.S0_PREFLIGHT, Stage.S2_PER_OP, Stage.S3_BIT_EXACT],
    )
    record = EvalTrain(fns, ctx).run()
    assert len(persisted) == 3
    visited = [v.stage for v in record.verdicts]
    assert visited == sorted(visited)
    assert [s.value for s in Stage] == [0, 1, 2, 3, 4, 8]  # S5, S6 and S7 were retired
    s3 = record.verdicts_for(BackendName.CUDAGRAPH, Stage.S3_BIT_EXACT)[0]
    assert s3.verdict is Verdict.SKIPPED_UPSTREAM_RED
    assert len(sink.events) == len(record.verdicts)


def test_a_reused_verdict_is_emitted_and_its_stage_function_never_runs() -> None:
    ctx = _ctx(_Sink(), list[int]())
    kept = _row(Stage.S2_PER_OP, BackendName.EAGER_GPU, Verdict.PASS)
    kept_global = _row(Stage.S1_AA_CALIBRATE, None, Verdict.PASS)
    ran: list[tuple[Stage, tuple[BackendName, ...]]] = []

    def fn(_ctx: TrainContext, lanes: Sequence[BackendName]) -> list[StageVerdict]:
        stage = _current[0]
        ran.append((stage, tuple(lanes)))
        return [_row(stage, lanes[0] if lanes else None, Verdict.PASS)]

    reused: dict[tuple[Stage, BackendName | None], StageVerdict] = {
        (Stage.S2_PER_OP, BackendName.EAGER_GPU): kept,
        (Stage.S1_AA_CALIBRATE, None): kept_global,
    }
    fns = _stage_fns(fn, [Stage.S1_AA_CALIBRATE, Stage.S2_PER_OP])
    record = EvalTrain(fns, ctx, reused).run()
    assert (Stage.S1_AA_CALIBRATE, ()) not in ran
    assert (Stage.S2_PER_OP, (BackendName.EAGER_GPU,)) not in ran
    assert (Stage.S2_PER_OP, (BackendName.CUDAGRAPH,)) in ran
    assert record.verdicts_for(BackendName.EAGER_GPU, Stage.S2_PER_OP) == (kept,)


def test_a_failed_preflight_never_runs_the_s1_global_stage() -> None:
    ran: list[Stage] = []

    def fn(_ctx: TrainContext, lanes: Sequence[BackendName]) -> list[StageVerdict]:
        stage = _current[0]
        ran.append(stage)
        verdict = Verdict.FAIL if stage is Stage.S0_PREFLIGHT else Verdict.PASS
        return [_row(stage, lanes[0] if lanes else None, verdict)]

    fns = _stage_fns(fn, [Stage.S0_PREFLIGHT, Stage.S1_AA_CALIBRATE])
    record = EvalTrain(fns, _ctx(_Sink(), [])).run()
    assert ran == [Stage.S0_PREFLIGHT]
    (s1,) = record.verdicts_for(None, Stage.S1_AA_CALIBRATE)
    assert s1.verdict is Verdict.SKIPPED_UPSTREAM_RED


def test_a_failed_global_stage_skips_every_lane_stage() -> None:
    def red_global(ctx: TrainContext, lanes: Sequence[BackendName]) -> list[StageVerdict]:
        return [_row(Stage.S1_AA_CALIBRATE, None, Verdict.FAIL)]

    ctx = _ctx(_Sink(), [])
    fns = [(Stage.S1_AA_CALIBRATE, red_global), *_stage_fns(_lane_fn(), [Stage.S2_PER_OP])]
    record = EvalTrain(fns, ctx).run()
    s2 = [v for v in record.verdicts if v.stage is Stage.S2_PER_OP]
    assert {v.verdict for v in s2} == {Verdict.SKIPPED_UPSTREAM_RED}
    assert len(s2) == 2


def test_a_non_finite_lane_is_a_fail_not_a_crash() -> None:
    def nan_lane(ctx: TrainContext, lanes: Sequence[BackendName]) -> list[StageVerdict]:
        if lanes[0] is BackendName.CUDAGRAPH:
            raise MarginInputError("NaN in the candidate metrics")
        return [_row(Stage.S3_BIT_EXACT, lanes[0], Verdict.PASS)]

    record = EvalTrain([(Stage.S3_BIT_EXACT, nan_lane)], _ctx(_Sink(), [])).run()
    got = {v.backend: v.verdict for v in record.verdicts}
    assert got == {BackendName.EAGER_GPU: Verdict.PASS, BackendName.CUDAGRAPH: Verdict.FAIL}


def test_a_backend_error_is_a_fail_for_that_lane_only() -> None:
    sink, persisted = _Sink(), list[int]()
    ctx = _ctx(sink, persisted)
    fns = _stage_fns(_lane_fn(fail_stage=Stage.S2_PER_OP), [Stage.S2_PER_OP])
    record = EvalTrain(fns, ctx).run()
    fails = [v for v in record.verdicts if v.verdict is Verdict.FAIL]
    assert {v.backend for v in fails} == {BackendName.EAGER_GPU, BackendName.CUDAGRAPH}
    assert "BackendError: boom" in fails[0].reason


def _abort(_ctx: TrainContext, _lanes: Sequence[BackendName]) -> list[StageVerdict]:
    raise CgevalError("abort")


def test_other_errors_abort_after_persisting() -> None:
    persisted = list[int]()
    with pytest.raises(CgevalError, match="abort"):
        EvalTrain([(Stage.S0_PREFLIGHT, _abort)], _ctx(_Sink(), persisted)).run()
    assert persisted == [0]


def test_stage_order_is_checked() -> None:
    ctx = _ctx(_Sink(), [])
    bad = _abort
    with pytest.raises(ValueError, match="Stage order"):
        EvalTrain([(Stage.S3_BIT_EXACT, bad), (Stage.S0_PREFLIGHT, bad)], ctx)


def test_a_stage_the_lane_role_does_not_use_is_a_not_applicable_row() -> None:
    sink, persisted = _Sink(), list[int]()
    ctx = _ctx(sink, persisted)
    tf32 = _Fake(BackendName.EAGER_GPU_TF32, Role.CHARACTERISED)
    ctx = replace(ctx, backends={**ctx.backends, BackendName.EAGER_GPU_TF32: tf32})
    record = EvalTrain(_stage_fns(_lane_fn(), [Stage.S2_PER_OP]), ctx).run()
    (row,) = record.verdicts_for(BackendName.EAGER_GPU_TF32, Stage.S2_PER_OP)
    assert row.verdict is Verdict.NOT_APPLICABLE
    assert "CHARACTERISED skips S2_PER_OP" in row.reason
