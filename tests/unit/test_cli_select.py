"""certify --stage / --lane: parsing, filtering, and the errors a user can hit."""

from types import SimpleNamespace
from typing import cast

import pytest

from cgeval.app.api import check_devices
from cgeval.app.eval_train import StageFn, TrainContext
from cgeval.app.selection import parse_stages, select_lanes, select_stages
from cgeval.cli.main import app
from cgeval.core.arithmetic import ArithmeticKey, Device, Impl, MatmulPrecision
from cgeval.core.errors import UsageError
from cgeval.core.ports import BackendName, Capabilities, Role
from cgeval.core.verdicts import Stage


def _stages() -> tuple[tuple[Stage, StageFn], ...]:
    def fn(ctx: TrainContext, lanes: object) -> list[object]:  # never called
        raise NotImplementedError

    run = cast(StageFn, fn)
    return tuple((s, run) for s in (Stage.S1_AA_CALIBRATE, Stage.S4_ONE_STEP_FP64, Stage.S8_REPORT))


def test_stage_names_parse_by_number_in_any_case() -> None:
    assert parse_stages(["s4", "S1", "S4_ONE_STEP_FP64"]) == (
        Stage.S1_AA_CALIBRATE,
        Stage.S4_ONE_STEP_FP64,
    )


def test_an_unknown_stage_lists_the_valid_ones() -> None:
    with pytest.raises(UsageError, match=r"unknown stage 'S9'.*S0"):
        _ = parse_stages(["S9"])


def test_the_report_always_runs_with_the_chosen_stages() -> None:
    kept = [s for s, _ in select_stages(_stages(), (Stage.S4_ONE_STEP_FP64,))]
    assert kept == [Stage.S4_ONE_STEP_FP64, Stage.S8_REPORT]


def test_a_stage_the_mode_does_not_run_is_refused() -> None:
    with pytest.raises(UsageError, match="S3 is not part of this certify mode"):
        _ = select_stages(_stages(), (Stage.S3_BIT_EXACT,))


def test_no_selection_keeps_every_stage_and_lane() -> None:
    mode = _stages()
    assert select_stages(mode, ()) == mode
    cpu = BackendName.CPU
    assert select_lanes((cpu,), (), (cpu,)) == (cpu,)


def test_chosen_lanes_come_after_the_reference_without_duplicates() -> None:
    cpu, mine = BackendName.CPU, BackendName("mine")
    assert select_lanes((cpu,), (mine, cpu), (cpu,)) == (cpu, mine)


class _Lane:
    def __init__(self, device: Device) -> None:
        self._device = device

    def capabilities(self) -> Capabilities:
        return Capabilities(
            ArithmeticKey(Impl.ORACLE, self._device, MatmulPrecision.FP32), Role.UNDER_TEST, 1, None
        )


def test_a_cuda_lane_in_cpu_mode_says_to_use_gpu() -> None:
    ctx = cast(TrainContext, SimpleNamespace(backends={BackendName("mine"): _Lane(Device.CUDA)}))
    with pytest.raises(UsageError, match="'mine' runs on cuda; use certify --gpu"):
        check_devices(ctx, frozenset({Device.CPU}))


def test_the_cli_reports_a_bad_stage_as_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    code = app(["certify", "--cpu", "--stage", "S9"])
    assert code != 0
    assert "unknown stage" in capsys.readouterr().err
