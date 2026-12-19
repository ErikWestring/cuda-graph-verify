"""cgeval bench: resolving a trainer, the verdict line and one tiny real CPU run."""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from cgeval.adapters.backends.eager import EagerBackend
from cgeval.app import registry
from cgeval.app.bench import RoundPlan
from cgeval.app.trainer_bench import (
    NOISY_AA_RATIO,
    BenchReport,
    BenchRow,
    BenchSettings,
    break_even_seed_steps,
    format_report,
    resolve_trainer,
    run_bench,
)
from cgeval.cli.main import app
from cgeval.core.errors import CgevalError, UsageError
from cgeval.core.ports import BackendName
from cgeval.core.spec import RunSpec

_EAGER_REF = f"{__name__}:CpuClone"


class CpuClone(EagerBackend):
    """A user trainer that is the CPU eager step under another name."""

    def __init__(self, name: BackendName, spec: RunSpec, split_seed: int) -> None:
        super().__init__(BackendName.CPU, spec, split_seed)


@pytest.fixture(autouse=True)
def _restore_registry() -> Iterator[None]:
    backends, sources = dict(registry._BACKENDS), dict(registry._SOURCES)
    yield
    registry._BACKENDS.clear()
    registry._BACKENDS.update(backends)
    registry._SOURCES.clear()
    registry._SOURCES.update(sources)


def _report(aa_ratio: float) -> BenchReport:
    mine = BenchRow(
        BackendName("my_trainer"), end_to_end_s=1.0, stepping_s=0.5, stepping_range_s=(0.4, 0.6)
    )
    base = BenchRow(BackendName.CPU, end_to_end_s=2.0, stepping_s=1.5, stepping_range_s=(1.4, 1.6))
    return BenchReport(
        mine,
        base,
        work_seed_steps=1000,
        aa_ratio=aa_ratio,
        trainer_ref="my_trainer:MyTrainer",
        n_steps=500,
        n_rounds=3,
    )


def test_the_certify_hint_repeats_the_trainer_as_typed() -> None:
    last = format_report(_report(1.04)).splitlines()[-1]
    assert last.endswith("--trainer my_trainer:MyTrainer")


def test_the_verdict_line_gives_both_speedups_and_the_noise() -> None:
    first = format_report(_report(1.04)).splitlines()[0]
    assert first == "my_trainer: 2.00x cpu end to end, 3.00x stepping only, noise 1.04 (OK)"


def test_a_noisy_baseline_replaces_the_verdict_and_points_at_the_fix() -> None:
    report = _report(NOISY_AA_RATIO + 0.1)
    text = format_report(report)
    assert report.is_noisy
    assert text.startswith("NOISY:")
    assert "rerun on an idle GPU" in text
    assert "x cpu end to end" not in text


def test_the_report_gives_the_break_even_in_seed_steps() -> None:
    # capture 0.5 s, saving 1.0 s over 1000 seed-steps: repaid after 500 seed-steps
    assert break_even_seed_steps(_report(1.0)) == pytest.approx(500.0)
    assert "repaid after 500 seed-steps" in format_report(_report(1.0))


def test_a_trainer_no_faster_than_its_baseline_has_no_break_even() -> None:
    slow = BenchReport(
        BenchRow(
            BackendName("my_trainer"), end_to_end_s=3.0, stepping_s=2.0, stepping_range_s=(1.9, 2.1)
        ),
        BenchRow(BackendName.CPU, end_to_end_s=2.0, stepping_s=1.5, stepping_range_s=(1.4, 1.6)),
        work_seed_steps=1000,
        aa_ratio=1.0,
        trainer_ref="my_trainer:MyTrainer",
        n_steps=500,
        n_rounds=3,
    )
    assert break_even_seed_steps(slow) is None
    assert "repaid" not in format_report(slow)


def test_the_report_says_it_is_not_a_certificate() -> None:
    assert "not a certificate" in format_report(_report(1.0))


def test_a_certified_report_names_its_results_and_the_step_time() -> None:
    text = format_report(replace(_report(1.0), certified=Path("runs/gpu/results.json")))
    assert "S1-S4 green" in text
    assert "step time" in text
    assert "not a certificate" not in text


def test_a_missing_certificate_stops_bench_before_timing(tmp_path: Path) -> None:
    settings = BenchSettings(_EAGER_REF, "cpu", 1, 2, 2, certified=tmp_path / "results.json")
    with pytest.raises(CgevalError, match="not a readable certify result"):
        run_bench(settings)


def test_a_missing_module_names_the_fix() -> None:
    with pytest.raises(UsageError, match="run from the folder that holds it"):
        resolve_trainer("no_such_module_xyz:Thing")


def test_a_missing_class_is_named() -> None:
    with pytest.raises(UsageError, match="has no class 'Nope'"):
        resolve_trainer("cgeval.adapters.backends.eager:Nope")


def test_a_module_class_is_registered_once_under_its_snake_case_name() -> None:
    first = resolve_trainer(_EAGER_REF)
    assert first.value == "cpu_clone"
    assert resolve_trainer(_EAGER_REF) is first


def test_a_trainer_cannot_be_its_own_baseline() -> None:
    settings = BenchSettings("cpu", "cpu", n_seeds=1, n_rounds=2, n_steps=2)
    with pytest.raises(UsageError, match="also passed as --baseline"):
        run_bench(settings)


def test_the_default_baseline_clash_explains_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    settings = BenchSettings("cpu", None, n_seeds=1, n_rounds=2, n_steps=2)
    with pytest.raises(UsageError, match="default baseline on this machine"):
        run_bench(settings)


@pytest.mark.timeout(30)  # run_bench trains the full-size model, about 5 s on one thread
def test_a_tiny_cpu_run_times_a_module_class_against_the_cpu_baseline() -> None:
    settings = BenchSettings(_EAGER_REF, "cpu", n_seeds=1, n_rounds=2, n_steps=2)
    report = run_bench(settings)
    assert report.trainer.name.value == "cpu_clone"
    assert report.baseline.name is BackendName.CPU
    assert report.trainer.end_to_end_s > 0.0
    assert report.work_seed_steps == 2


def test_the_bench_command_prints_the_table(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The command prints the report; the timed run itself is the real tiny run above."""

    def fake_run_bench(settings: BenchSettings) -> BenchReport:
        return _report(1.0)

    monkeypatch.setattr("cgeval.cli.main.run_bench", fake_run_bench)
    code = app(
        ["bench", _EAGER_REF, "--baseline", "cpu", "--seeds", "1", "--rounds", "2", "--steps", "2"]
    )
    out = capsys.readouterr().out
    assert "seed-steps/s" in out
    assert code in (0, 1)


def test_a_single_round_is_refused() -> None:
    with pytest.raises(UsageError, match="at least 2"):
        BenchSettings("cpu", "cpu", n_seeds=1, n_rounds=1, n_steps=2)


def test_a_certified_config_without_its_certificate_is_refused(tmp_path: Path) -> None:
    with pytest.raises(UsageError, match="--certified-config needs --certified"):
        BenchSettings(
            "cpu", "cpu", n_seeds=1, n_rounds=2, n_steps=2, certified_config=tmp_path / "c.toml"
        )


def test_a_failed_build_shows_the_hidden_output_then_raises(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(name: BackendName, spec: RunSpec, split_seed: int) -> EagerBackend:
        print("Moving model to device")
        raise RuntimeError("no device")

    monkeypatch.setattr("cgeval.app.trainer_bench.build_backend", broken)
    with pytest.raises(RuntimeError, match="no device"):
        _ = run_bench(BenchSettings(_EAGER_REF, "cpu", n_seeds=1, n_rounds=2, n_steps=2))
    assert "Moving model to device" in capsys.readouterr().err


def test_a_negative_warm_up_count_is_refused() -> None:
    with pytest.raises(ValueError, match="n_warmup must not be negative"):
        RoundPlan((1,), n_rounds=1, order_seed=0, n_warmup=-1)


def test_a_throttled_card_withholds_every_speed_number() -> None:
    text = format_report(replace(_report(1.0), throttled=frozenset({BackendName.CUDAGRAPH})))
    assert text.startswith("THROTTLED: the card throttled while timing cudagraph")
    assert "seed-steps/s" not in text
    assert "stepping only" not in text


def test_the_report_states_sample_size_range_and_method() -> None:
    text = format_report(_report(1.0))
    assert "medians of 3 interleaved rounds" in text
    assert "my_trainer 0.4-0.6 s" in text
