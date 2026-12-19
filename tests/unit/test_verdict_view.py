import io

import pytest

from cgeval.adapters.report_render import render_markdown
from cgeval.adapters.terminal_render import make_console, render_live_line, render_summary
from cgeval.app.eval_train import StageEvent
from cgeval.cli.main import _PrintSink
from cgeval.core.numerics.margins import OpCheck, OpKind, OpOutcome
from cgeval.core.numerics.op_checks import OpChecks
from cgeval.core.ports import BackendName
from cgeval.core.results_schema import ResultsV2
from cgeval.core.verdict_view import Light, light_of, overall_light, parity_rows, summary_line
from cgeval.core.verdicts import Stage, StageVerdict, Verdict


def _v(
    stage: Stage,
    lane: BackendName | None,
    verdict: Verdict,
    measured: dict[str, float] | None = None,
    thresholds: dict[str, float] | None = None,
) -> StageVerdict:
    return StageVerdict(
        stage=stage,
        backend=lane,
        verdict=verdict,
        measured=measured or {},
        thresholds=thresholds or {},
        reason="r",
        duration_s=0.0,
    )


def _results(*verdicts: StageVerdict) -> ResultsV2:
    return ResultsV2.model_construct(
        spec_digest="a" * 64,
        verdicts=verdicts,
        op_checks=(),
    )


_RUN = _results(
    _v(
        Stage.S3_BIT_EXACT,
        BackendName.CPU,
        Verdict.PASS,
        measured={"max_ulp": 0.0},
        thresholds={"max_ulp": 0.0},
    ),
    _v(
        Stage.S4_ONE_STEP_FP64,
        BackendName.CUDAGRAPH,
        Verdict.FAIL,
        measured={"rel": 3e-6},
        thresholds={"rel": 1e-6},
    ),
    _v(Stage.S4_ONE_STEP_FP64, BackendName.CUDAGRAPH, Verdict.SKIPPED_UPSTREAM_RED),
)


@pytest.mark.parametrize(
    ("verdict", "light"),
    [
        (Verdict.PASS, Light.GREEN),
        (Verdict.FAIL, Light.RED),
        (Verdict.SKIPPED_UPSTREAM_RED, Light.GREY),
        (Verdict.NOT_APPLICABLE, Light.GREY),
    ],
)
def test_every_verdict_has_one_light(verdict: Verdict, light: Light) -> None:
    assert light_of(verdict) is light


def test_red_beats_green() -> None:
    assert overall_light(_RUN) is Light.RED
    green = _results(_v(Stage.S3_BIT_EXACT, BackendName.CPU, Verdict.PASS))
    assert overall_light(green) is Light.GREEN
    assert summary_line(_RUN) == "🔴 FAIL: 1 PASS, 1 FAIL, 1 not run"


def test_parity_rows_name_the_mode_measured_limit_and_result() -> None:
    rows = parity_rows(_RUN)
    assert [(r.check, r.mode, r.measured, r.limit, r.light) for r in rows] == [
        ("S3 cpu max_ulp", "bit-exact", "0", "0", Light.GREEN),
        ("S4 cudagraph rel", "limit", "3e-06", "1e-06", Light.RED),
        ("S4 cudagraph", "-", "-", "-", Light.GREY),
    ]


def test_markdown_has_a_summary_line_and_the_parity_table() -> None:
    text = render_markdown(_RUN)
    assert "**🔴 FAIL: 1 PASS, 1 FAIL, 1 not run**" in text
    assert "| S3 cpu max_ulp | bit-exact | 0 | 0 | 🟢 PASS |" in text
    assert "| S4 cudagraph rel | limit | 3e-06 | 1e-06 | 🔴 FAIL |" in text
    assert text == render_markdown(_RUN)
    assert "\x1b" not in text


def test_terminal_output_is_plain_off_a_tty_and_ends_with_the_exit_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    buf = io.StringIO()
    code = render_summary(make_console(buf), _RUN)
    text = buf.getvalue()
    assert code == 1
    assert "\x1b" not in text
    assert "● PASS" in text and "● FAIL" in text and "● not run" in text
    assert "Parity checks" in text and "bit-exact" in text
    assert text.rstrip().endswith("exit status 1 (see FAIL rows above)")


def test_a_green_run_exits_zero() -> None:
    buf = io.StringIO()
    green = _results(_v(Stage.S3_BIT_EXACT, BackendName.CPU, Verdict.PASS))
    assert render_summary(make_console(buf), green) == 0
    assert "exit status 0" in buf.getvalue()


def _op(op: str, kind: OpKind, measured: float, outcome: OpOutcome) -> OpCheck:
    return OpCheck.model_construct(
        op=op, kind=kind, measured_max_rel=measured, margin_rel=1e-6, outcome=outcome
    )


def test_per_op_checks_become_s2_rows_before_the_lane_rows() -> None:
    checks = (
        _op("matmul", OpKind.INNER_PRODUCT, 4e-7, OpOutcome.WITHIN),
        _op("adamw", OpKind.ADAMW, 3e-6, OpOutcome.EXCEEDED),
        _op("argmax", OpKind.EXACT, 0.0, OpOutcome.WITHIN),
    )
    run = ResultsV2.model_construct(
        spec_digest="a" * 64,
        verdicts=_RUN.verdicts,
        op_checks=(OpChecks.model_construct(device="cuda", checks=checks),),
    )
    rows = parity_rows(run)
    assert [(r.check, r.mode, r.measured, r.limit, r.light) for r in rows[:3]] == [
        ("S2 cuda matmul", "limit", "4e-07", "1e-06", Light.GREEN),
        ("S2 cuda adamw", "limit", "3e-06", "1e-06", Light.RED),
        ("S2 cuda argmax", "bit-exact", "0", "1e-06", Light.GREEN),
    ]
    assert len(rows) == 3 + len(parity_rows(_RUN))


def test_a_run_level_verdict_fills_its_stage_row_in_the_grid() -> None:
    buf = io.StringIO()
    run = _results(
        _v(Stage.S3_BIT_EXACT, BackendName.CPU, Verdict.PASS),
        _v(Stage.S1_AA_CALIBRATE, None, Verdict.FAIL),
    )
    assert render_summary(make_console(buf), run) == 1
    row = next(line for line in buf.getvalue().splitlines() if "S1_AA_CALIBRATE" in line)
    assert "● FAIL" in row


def test_a_live_line_names_the_stage_lane_verdict_and_comparison() -> None:
    buf = io.StringIO()
    render_live_line(make_console(buf), "S3_BIT_EXACT", "cudagraph", Verdict.PASS, "0 ulp")
    line = buf.getvalue()
    assert line.startswith("S3_BIT_EXACT") and "cudagraph" in line
    assert "● PASS" in line and line.rstrip().endswith("0 ulp")


def test_the_cli_progress_sink_prints_one_line_per_event_with_a_dash_for_a_run_level_one(
    capsys: pytest.CaptureFixture[str],
) -> None:
    sink = _PrintSink()
    sink.on_event(StageEvent(Stage.S0_PREFLIGHT, None, "env pin", None, None, Verdict.PASS, 0.0))
    sink.on_event(
        StageEvent(Stage.S3_BIT_EXACT, BackendName.CPU, "1 ulp", 1.0, 0.0, Verdict.FAIL, 0.0)
    )
    first, second = capsys.readouterr().out.splitlines()
    assert first.split()[:2] == ["S0_PREFLIGHT", "-"] and "● PASS" in first
    assert second.split()[:2] == ["S3_BIT_EXACT", "cpu"] and "● FAIL" in second


def test_a_row_within_its_limit_stays_green_in_a_failed_stage() -> None:
    failed = _v(Stage.S3_BIT_EXACT, BackendName.CPU, Verdict.FAIL)
    two = failed.model_copy(
        update={
            "measured": {"max_ulp": 3.0, "lane_coupling": 0.0},
            "thresholds": {"max_ulp": 0.0, "lane_coupling": 0.0},
        }
    )
    assert [r.light for r in parity_rows(_results(two))] == [Light.RED, Light.GREEN]
    hidden = two.model_copy(update={"measured": {"max_ulp": 0.0, "lane_coupling": 0.0}})
    rows = parity_rows(_results(hidden))
    assert [r.light for r in rows] == [Light.GREEN, Light.GREEN, Light.RED]
