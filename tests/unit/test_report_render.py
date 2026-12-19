import pytest

from cgeval.adapters.report_render import render_markdown
from cgeval.core.ports import BackendName
from cgeval.core.results_schema import ResultsV2
from cgeval.core.verdicts import BitCheck, ParityCell, Stage, StageVerdict, Verdict


def _results() -> ResultsV2:
    return ResultsV2.model_construct(spec_digest="a" * 64, verdicts=(), op_checks=())


def test_a_run_level_verdict_is_rendered_with_its_reason() -> None:
    s0 = StageVerdict(
        stage=Stage.S0_PREFLIGHT,
        backend=None,
        verdict=Verdict.FAIL,
        measured={},
        thresholds={},
        reason="SM clock not locked | run nvidia-smi -lgc",
        duration_s=0.0,
    )
    text = render_markdown(_results().model_copy(update={"verdicts": (s0,)}))
    assert "| S0_PREFLIGHT | 🔴 FAIL | SM clock not locked \\| run nvidia-smi -lgc |" in text


def test_the_markdown_is_deterministic() -> None:
    results = _results()
    assert render_markdown(results) == render_markdown(results)


def test_a_lane_without_a_verdict_at_a_stage_shows_a_dash_in_that_cell() -> None:
    def verdict(stage: Stage, lane: BackendName) -> StageVerdict:
        return StageVerdict(
            stage=stage,
            backend=lane,
            verdict=Verdict.PASS,
            measured={},
            thresholds={},
            reason="ok",
            duration_s=0.0,
        )

    done = (
        verdict(Stage.S2_PER_OP, BackendName.CPU),
        verdict(Stage.S2_PER_OP, BackendName.CUDAGRAPH),
    )
    only_cpu = verdict(Stage.S3_BIT_EXACT, BackendName.CPU)
    text = render_markdown(_results().model_copy(update={"verdicts": (*done, only_cpu)}))
    assert "| S2_PER_OP | 🟢 PASS | 🟢 PASS |" in text
    assert "| S3_BIT_EXACT | 🟢 PASS | - |" in text


def _s3(*cells: ParityCell) -> StageVerdict:
    return StageVerdict(
        stage=Stage.S3_BIT_EXACT,
        backend=BackendName.CUDAGRAPH,
        verdict=Verdict.FAIL,
        measured={},
        thresholds={},
        reason="",
        duration_s=0.0,
        parity_cells=cells,
    )


def test_the_matrix_fails_an_owed_cell_by_name_and_never_shows_a_not_owed_pair_as_passing() -> None:
    cg, cpu = BackendName.CUDAGRAPH, BackendName.CPU
    broken = BitCheck(
        metrics_max_ulp=0,
        weights_max_ulp=1,
        optimizer_max_ulp=0,
        first_difference="step 10 in seed 7 params.w",
    )
    s3 = _s3(
        ParityCell(trainer=cg, against=cg, check=broken),
        ParityCell(trainer=cg, against=cpu, check=None),
    )
    text = render_markdown(_results().model_copy(update={"verdicts": (s3,)}))
    row = "| cudagraph | own rerun | 0 ULP | 1 ULP | 0 ULP | 🔴 FAIL, first difference at step 10"
    assert row + " in seed 7 params.w |" in text
    assert "| cudagraph | cpu | - | - | - | not owed (different arithmetic) |" in text


def test_an_own_rerun_cannot_be_marked_as_not_owing_parity() -> None:
    with pytest.raises(ValueError, match="owes bit parity with its own rerun"):
        ParityCell(trainer=BackendName.CPU, against=BackendName.CPU, check=None)
