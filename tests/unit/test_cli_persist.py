"""A run that dies after a stage still leaves that stage's verdicts in verdicts.json."""

from pathlib import Path

import pytest
from pydantic import TypeAdapter

from cgeval.app import api as main
from cgeval.app.eval_train import TrainContext
from cgeval.app.record import RunRecord
from cgeval.core.arithmetic import ArithmeticKey, Device, Impl, MatmulPrecision
from cgeval.core.ports import BackendName, Capabilities, Role
from cgeval.core.verdicts import Stage, StageVerdict, Verdict

_DONE = StageVerdict(
    stage=Stage.S2_PER_OP,
    backend=BackendName.CPU,
    verdict=Verdict.PASS,
    measured={"worst": 0.5},
    thresholds={"worst": 1.0},
    reason="ok",
    duration_s=1.0,
)


class _CrashAfterOneStage:
    def __init__(self, _stages: object, ctx: TrainContext, _reused: object) -> None:
        self._ctx = ctx

    def run(self) -> RunRecord:
        self._ctx.record.add(_DONE)
        self._ctx.persist(self._ctx.record)
        raise RuntimeError("killed mid-run")


def _stub(*_args: object) -> None:
    return None


class _CpuLane:
    def capabilities(self) -> Capabilities:
        key = ArithmeticKey(Impl.ORACLE, Device.CPU, MatmulPrecision.FP32)
        return Capabilities(key, Role.REFERENCE, 1, None)


def _cpu_lane(*_args: object) -> _CpuLane:
    return _CpuLane()


def test_a_crash_after_a_stage_keeps_its_verdicts_on_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main, "EvalTrain", _CrashAfterOneStage)
    monkeypatch.setattr(main, "build_backend", _cpu_lane)
    monkeypatch.setattr(main, "build_fp64_reference", _stub)
    with pytest.raises(RuntimeError, match="killed mid-run"):
        _ = main.certify_cpu(tmp_path)
    saved = TypeAdapter(tuple[StageVerdict, ...]).validate_json(
        (tmp_path / "verdicts.json").read_text(encoding="utf-8")
    )
    assert saved == (_DONE,)
