from pathlib import Path

import pytest

from cgeval.adapters.report_render import render_markdown
from cgeval.adapters.run_store import RunStore
from cgeval.app.api import NANDA_SPEC
from cgeval.app.eval_train import StageEvent, TrainContext
from cgeval.app.record import ArtefactKey, RunRecord
from cgeval.app.stages.s8_report import run_s8
from cgeval.core.env_rules import EnvPin
from cgeval.core.ports import BackendName
from cgeval.core.results_schema import ResultsV2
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


class _Sink:
    def on_event(self, event: StageEvent) -> None:
        pass


def _v(stage: Stage, lane: BackendName, verdict: Verdict) -> StageVerdict:
    return StageVerdict(
        stage=stage,
        backend=lane,
        verdict=verdict,
        measured={},
        thresholds={},
        reason="r",
        duration_s=0.0,
    )


def _ctx() -> TrainContext:
    record = RunRecord()
    record.add(_v(Stage.S3_BIT_EXACT, BackendName.CPU, Verdict.PASS))
    record.add(_v(Stage.S3_BIT_EXACT, BackendName.CUDAGRAPH, Verdict.FAIL))
    return TrainContext(
        spec=_SPEC,
        seeds=SeedPlan(),
        backends={},
        record=record,
        progress=_Sink(),
        persist=lambda rec: None,
        env_pin=EnvPin(torch_version="2.0", driver_major_min=500),
        clocks_locked=False,
    )


def test_s8_publishes_results_and_names_the_red_lane() -> None:
    ctx = _ctx()
    (v,) = run_s8(ctx, ())
    assert v.stage is Stage.S8_REPORT
    assert v.verdict is Verdict.PASS
    results = ctx.record.get(ArtefactKey.RESULTS, ResultsV2)
    assert results.red_lanes == ("cudagraph",)
    assert not results.is_green


def test_the_record_is_green_exactly_when_no_verdict_fails() -> None:
    ctx = _ctx()
    _ = run_s8(ctx, ())
    base = ctx.record.get(ArtefactKey.RESULTS, ResultsV2)

    def _with(*verdicts: StageVerdict) -> ResultsV2:
        return base.model_copy(update={"verdicts": verdicts})

    green = _with(
        _v(Stage.S3_BIT_EXACT, BackendName.CPU, Verdict.PASS),
        _v(Stage.S3_BIT_EXACT, BackendName.CUDAGRAPH, Verdict.PASS),
    )
    assert green.is_green and green.red_lanes == ()
    red = _with(
        _v(Stage.S3_BIT_EXACT, BackendName.VECTORIZED, Verdict.FAIL),
        _v(Stage.S3_BIT_EXACT, BackendName.CUDAGRAPH, Verdict.FAIL),
        _v(Stage.S4_ONE_STEP_FP64, BackendName.VECTORIZED, Verdict.FAIL),
    )
    assert not red.is_green and red.red_lanes == ("vectorized", "cudagraph")


def test_a_failing_write_removes_its_temporary_file_and_re_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _no_rename(self: Path, target: object) -> Path:
        raise OSError("disk full")

    run_dir = tmp_path / "run"
    store = RunStore(run_dir)
    monkeypatch.setattr(Path, "replace", _no_rename)
    with pytest.raises(OSError, match="disk full"):
        _ = store.write_verdicts(())
    assert list(run_dir.iterdir()) == []


def test_the_report_is_deterministic_and_written_atomically(tmp_path: Path) -> None:
    ctx = _ctx()
    run_s8(ctx, ())
    results = ctx.record.get(ArtefactKey.RESULTS, ResultsV2)
    text = render_markdown(results)
    assert text == render_markdown(results)
    assert "| S3_BIT_EXACT | 🟢 PASS | 🔴 FAIL |" in text
    json_path, md_path = RunStore(tmp_path / "run").write_results(results, text)
    assert ResultsV2.model_validate_json(json_path.read_text()) == results
    assert md_path.read_text() == text
    assert not [p for p in (tmp_path / "run").iterdir() if p.name.startswith(".")]
