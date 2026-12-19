from dataclasses import replace

from cgeval.app.api import NANDA_SPEC
from cgeval.app.eval_train import TrainContext
from cgeval.app.record import ArtefactKey, RunRecord
from cgeval.app.stages.s0_preflight import run_s0
from cgeval.core.env_rules import FIX_TEXT, EnvPin, EnvRecord, PreflightCheck
from cgeval.core.spec import OptimSpec, RunSpec, SeedPlan
from cgeval.core.verdicts import Verdict

_PIN = EnvPin(torch_version="2.9.0", driver_major_min=550)


def _env(**over: object) -> EnvRecord:
    base = EnvRecord(
        gpu_name=_PIN.gpu_name,
        gpu_uuid_hash="u",
        driver_version="560.1",
        cuda_version="12.8",
        torch_version="2.9.0",
        cublas_workspace=_PIN.cublas_workspace,
        deterministic_algorithms=True,
        tf32_matmul=False,
        tf32_cudnn=False,
        cpu_model="cpu",
        threads=4,
        python_version="3.12",
        git_commit="abc",
        clocks_locked=True,
        other_compute_pids=(),
    )
    return base.model_copy(update=over)


class _Silent:
    def on_event(self, event: object) -> None:
        return None


def _ctx() -> TrainContext:
    spec = RunSpec(
        NANDA_SPEC.model,
        OptimSpec(lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=1.0),
        0.3,
        20,
        10,
        10,
    )
    return TrainContext(
        spec=spec,
        seeds=SeedPlan(),
        backends={},
        record=RunRecord(),
        progress=_Silent(),
        persist=lambda _r: None,
        env_pin=_PIN,
        clocks_locked=True,
    )


def test_a_fit_environment_passes_and_is_stored() -> None:
    ctx = _ctx()
    (v,) = run_s0(ctx, (), capture=lambda _locked: _env())
    assert v.verdict is Verdict.PASS and v.backend is None
    assert ctx.record.get(ArtefactKey.ENV, EnvRecord).gpu_uuid_hash == "u"


def test_every_violated_condition_is_named_in_the_fail_reason() -> None:
    ctx = _ctx()
    bad = _env(tf32_matmul=True, torch_version="2.1.0", other_compute_pids=(7,))
    (v,) = run_s0(ctx, (), capture=lambda _locked: bad)
    assert v.verdict is Verdict.FAIL and v.measured["problems"] == 3.0
    assert "tf32_off" in v.reason and "torch_version" in v.reason and "gpu_exclusive" in v.reason
    assert replace(ctx, clocks_locked=False).clocks_locked is False


def test_a_waived_condition_passes_and_is_named_in_the_reason() -> None:
    waived = frozenset({PreflightCheck.CLOCKS_LOCKED, PreflightCheck.GPU_EXCLUSIVE})
    ctx = replace(_ctx(), env_pin=replace(_PIN, waived=waived))
    env = _env(clocks_locked=False, other_compute_pids=(7,))
    (v,) = run_s0(ctx, (), capture=lambda _locked: env)
    assert v.verdict is Verdict.PASS
    assert v.reason.endswith("(waived by the caller: clocks_locked, gpu_exclusive)")


def test_the_fail_reason_holds_expected_found_and_fix() -> None:
    (v,) = run_s0(_ctx(), (), capture=lambda _locked: _env(torch_version="2.1.0"))
    assert "torch_version: expected 2.9.0, found 2.1.0" in v.reason
    assert f"(fix: {FIX_TEXT[PreflightCheck.TORCH_VERSION]})" in v.reason
