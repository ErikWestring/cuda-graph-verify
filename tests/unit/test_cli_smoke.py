import argparse
import re
import runpy
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from cgeval.app import api
from cgeval.app.api import NANDA_SPEC, certify_cpu
from cgeval.app.canary import CanaryResult, CanaryStatus
from cgeval.cli import main as cli_main
from cgeval.cli.main import app
from cgeval.core.errors import ConfigError, EnvProbeError
from cgeval.core.planted_bugs import PlantedBug
from cgeval.core.ports import BackendName, CheckpointPolicy, TrainerBackend
from cgeval.core.results_schema import ResultsV2
from cgeval.core.spec import RunSpec
from cgeval.core.verdicts import Stage, StageVerdict, Verdict


def _fake_results(*, green: bool) -> ResultsV2:
    verdict = Verdict.PASS if green else Verdict.FAIL
    row = StageVerdict(
        stage=Stage.S3_BIT_EXACT,
        backend=BackendName.CPU,
        verdict=verdict,
        measured={},
        thresholds={},
        reason="r",
        duration_s=0.0,
    )
    return ResultsV2.model_construct(verdicts=(row,), op_checks=())


@pytest.fixture
def green_spec(short_spec: RunSpec) -> RunSpec:
    """The canary spec with two 16-wide heads: green on the CPU, still seconds to run.

    The canary spec's 8-wide heads compute attn_scores exactly, and S2 reads zero error as vacuous.
    """
    return replace(short_spec, model=replace(short_spec.model, n_heads=2))


@pytest.mark.e2e
def test_certify_cpu_runs_s1_to_s4_green_and_writes_the_report(
    tmp_path: Path, green_spec: RunSpec
) -> None:
    results = certify_cpu(tmp_path / "run", green_spec)
    assert results.red_lanes == ()
    stages = {v.stage for v in results.verdicts}
    assert {Stage.S1_AA_CALIBRATE, Stage.S2_PER_OP, Stage.S4_ONE_STEP_FP64} <= stages
    # One verdict per stage that ran on the CPU lane; S8 assembles the results and adds none.
    assert [v.stage for v in results.verdicts] == [
        Stage.S1_AA_CALIBRATE,
        Stage.S2_PER_OP,
        Stage.S3_BIT_EXACT,
        Stage.S4_ONE_STEP_FP64,
    ]
    assert all(v.verdict is Verdict.PASS for v in results.verdicts)
    assert (tmp_path / "run" / "results.json").is_file()
    assert "S4_ONE_STEP_FP64" in (tmp_path / "run" / "report.md").read_text()


@pytest.mark.e2e
def test_the_cli_exit_code_is_zero_when_green(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, green_spec: RunSpec
) -> None:
    monkeypatch.setattr(cli_main, "NANDA_SPEC", green_spec)
    assert app(["certify", "--cpu", "--out", str(tmp_path / "out")]) == 0


def test_the_cli_exit_code_is_one_when_not_green(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _red(*_args: object) -> ResultsV2:
        return _fake_results(green=False)

    monkeypatch.setattr(cli_main, "certify_cpu", _red)
    assert app(["certify", "--cpu", "--out", str(tmp_path / "out")]) == 1


def test_the_gpu_mode_hands_its_out_dir_and_clock_to_certify_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[Path, int | None]] = []

    def _gpu(out: Path, sm_mhz: int | None, *_rest: object) -> ResultsV2:
        seen.append((out, sm_mhz))
        return _fake_results(green=True)

    monkeypatch.setattr(cli_main, "certify_gpu", _gpu)
    assert app(["certify", "--gpu", "--sm-mhz", "1500", "--out", str(tmp_path)]) == 0
    assert seen == [(tmp_path, 1500)]


def test_the_cpu_checkpoint_interval_becomes_a_policy_in_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policies: list[object] = []

    def _cpu(_out: Path, _spec: object, policy: object, *_rest: object) -> ResultsV2:
        policies.append(policy)
        return _fake_results(green=True)

    monkeypatch.setattr(cli_main, "certify_cpu", _cpu)
    args = ["certify", "--cpu", "--checkpoint-every-min", "2", "--out", str(tmp_path)]
    assert app(args) == 0
    assert policies == [CheckpointPolicy(tmp_path / "checkpoints", 120.0)]


def test_demo_canary_marks_each_status_with_a_light(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [
        CanaryResult(PlantedBug.WRONG_BETA2, Stage.S2_PER_OP, status, "d")
        for status in (CanaryStatus.KILLED, CanaryStatus.SURVIVED, CanaryStatus.NOT_RUN)
    ]

    def _matrix(_spec: object, _gpu: bool) -> list[CanaryResult]:
        return rows

    def _write(*_args: object) -> None:
        return None

    monkeypatch.setattr(cli_main, "run_all_canaries", _matrix)
    monkeypatch.setattr(cli_main, "write_kill_matrix", _write)
    app(["demo-canary", "--out", str(tmp_path), "--readme", str(tmp_path / "README.md")])
    lines = capsys.readouterr().out.splitlines()[1:]
    assert [line[0] for line in lines] == ["🟢", "🔴", "⚪"]


def test_a_surviving_fault_makes_demo_canary_exit_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = CanaryResult(PlantedBug.WRONG_BETA2, Stage.S2_PER_OP, CanaryStatus.SURVIVED, "planted")

    def _matrix(_spec: object, _gpu: bool) -> list[CanaryResult]:
        return [row]

    def _write(*_args: object) -> None:
        return None

    monkeypatch.setattr(cli_main, "run_all_canaries", _matrix)
    monkeypatch.setattr(cli_main, "write_kill_matrix", _write)
    argv = ["demo-canary", "--out", str(tmp_path), "--readme", str(tmp_path / "README.md")]
    assert app(argv) == 1
    killed = replace(row, status=CanaryStatus.KILLED)

    def _killed(_spec: object, _gpu: bool) -> list[CanaryResult]:
        return [killed]

    monkeypatch.setattr(cli_main, "run_all_canaries", _killed)
    assert app(argv) == 0


def test_a_bad_config_exits_2_with_the_file_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "absent.toml"
    code = app(["certify", "--cpu", "--config", str(missing), "--out", str(tmp_path / "out")])
    assert code == 2
    assert str(missing) in capsys.readouterr().err
    assert not (tmp_path / "out" / "results.json").exists()


def _raise_env_probe(*_args: object) -> ResultsV2:
    raise EnvProbeError("nvidia-smi is not on PATH")


def test_a_run_error_exits_1_with_one_line_and_no_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli_main, "certify_cpu", _raise_env_probe)
    assert app(["certify", "--cpu", "--out", str(tmp_path / "out")]) == 1
    err = capsys.readouterr().err
    assert err == "cgeval: error: nvidia-smi is not on PATH\n"


def test_verbose_reraises_the_run_error_for_its_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_main, "certify_cpu", _raise_env_probe)
    with pytest.raises(EnvProbeError, match="nvidia-smi"):
        _ = app(["--verbose", "certify", "--cpu", "--out", str(tmp_path / "out")])


def test_verbose_reraises_a_usage_error_too(tmp_path: Path) -> None:
    missing = tmp_path / "absent.toml"
    with pytest.raises(ConfigError, match=re.escape(str(missing))):
        _ = app(["--verbose", "certify", "--cpu", "--config", str(missing)])


@pytest.mark.parametrize("command", ["certify", "demo-canary"])
def test_each_command_help_ends_with_a_runnable_example(
    command: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        _ = app([command, "--help"])
    assert exc.value.code == 0
    assert f"examples:\n  cgeval {command} " in capsys.readouterr().out


def test_a_cpu_run_hands_its_checkpoint_policy_to_the_cpu_lane(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: dict[BackendName, CheckpointPolicy | None] = {}

    class _Stop(Exception):
        pass

    def fake_build(
        name: BackendName, _spec: RunSpec, _split: int, checkpoint: CheckpointPolicy | None
    ) -> TrainerBackend:
        seen[name] = checkpoint
        raise _Stop

    monkeypatch.setattr(api, "build_backend", fake_build)
    policy = CheckpointPolicy(tmp_path / "ck", 300.0)
    with pytest.raises(_Stop):
        _ = api.certify_cpu(tmp_path, NANDA_SPEC, policy)
    assert seen == {BackendName.CPU: policy}


def test_a_clock_lock_with_the_cpu_mode_is_a_parser_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc:
        _ = app(["certify", "--cpu", "--sm-mhz", "1500"])
    assert exc.value.code == 2
    assert "--sm-mhz is for --gpu only" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags",
    [["--waive", "clocks_locked"], ["--no-clock-lock"], ["--reuse-results", "prior.json"]],
)
def test_a_gpu_only_flag_with_the_cpu_mode_is_a_parser_error(
    flags: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        _ = app(["certify", "--cpu", *flags])
    assert exc.value.code == 2
    assert "are for --gpu only" in capsys.readouterr().err


def test_no_clock_lock_contradicts_sm_mhz(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        _ = app(["certify", "--gpu", "--no-clock-lock", "--sm-mhz", "2100"])
    assert exc.value.code == 2
    assert "contradicts --sm-mhz" in capsys.readouterr().err


def test_certify_takes_exactly_one_mode(capsys: pytest.CaptureFixture[str]) -> None:
    for argv in (["certify"], ["certify", "--cpu", "--gpu"]):
        with pytest.raises(SystemExit) as exc:
            _ = app(argv)
        assert exc.value.code == 2, argv
    assert "--cpu" in capsys.readouterr().err


def test_the_certify_parser_has_no_seed_option(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        _ = app(["certify", "--help"])
    assert exc.value.code == 0
    assert not re.findall(r"--[\w-]*seed", capsys.readouterr().out)


@pytest.mark.timeout(30)  # a fresh interpreter imports torch and transformer_lens, 3 s idle
def test_python_dash_m_cgeval_reaches_the_cli() -> None:
    done = subprocess.run(
        [sys.executable, "-m", "cgeval", "--help"], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0
    assert "certify" in done.stdout


def test_the_main_module_exits_with_the_exit_code_of_the_cli(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-process, so the module's own lines are measured (the subprocess test cannot be)."""
    monkeypatch.setattr(sys, "argv", ["cgeval", "demo-canary", "--help"])
    with pytest.raises(SystemExit) as exc:
        _ = runpy.run_module("cgeval", run_name="__main__")
    assert exc.value.code == 0


@pytest.mark.parametrize(
    ("is_gpu", "config", "expected"),
    [
        (False, None, "runs/cpu-smoke"),
        (True, None, "runs/gpu"),
        (False, Path("configs/nanda-113.toml"), "runs/nanda-113-cpu"),
    ],
)
def test_each_config_gets_its_own_default_results_dir(
    is_gpu: bool, config: Path | None, expected: str
) -> None:
    args = argparse.Namespace(gpu=is_gpu, config=config)
    assert str(cli_main._default_out(args)) == expected
