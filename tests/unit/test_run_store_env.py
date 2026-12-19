from pathlib import Path

import pytest

from cgeval.adapters.run_store import RunStore, read_results
from cgeval.core.env_rules import EnvRecord
from cgeval.core.errors import ResultsSchemaError
from cgeval.core.results_schema import ResultsV2

_ENV = EnvRecord(
    gpu_name="NVIDIA GeForce RTX 4090",
    gpu_uuid_hash="h",
    driver_version="1",
    cuda_version="12",
    torch_version="2",
    cublas_workspace=":4096:8",
    deterministic_algorithms=True,
    tf32_matmul=False,
    tf32_cudnn=False,
    cpu_model="cpu",
    threads=1,
    python_version="3.12",
    git_commit="abc",
    clocks_locked=True,
    other_compute_pids=(),
)


def _results(env: EnvRecord | None) -> ResultsV2:
    return ResultsV2(
        spec_digest="d",
        env=env,
        calibration=None,
        op_checks=(),
        verdicts=(),
    )


def test_env_json_is_written_when_the_run_measured_an_environment(tmp_path: Path) -> None:
    RunStore(tmp_path).write_results(_results(_ENV), "r")
    assert EnvRecord.model_validate_json((tmp_path / "env.json").read_text()) == _ENV


def test_no_env_json_without_an_environment(tmp_path: Path) -> None:
    RunStore(tmp_path).write_results(_results(None), "r")
    assert not (tmp_path / "env.json").exists()


def test_written_results_read_back_equal(tmp_path: Path) -> None:
    results = _results(_ENV)
    RunStore(tmp_path).write_results(results, "r")
    assert read_results(tmp_path) == results


def test_a_results_file_off_the_schema_raises(tmp_path: Path) -> None:
    (tmp_path / "results.json").write_text('{"spec_digest": 1}')
    with pytest.raises(ResultsSchemaError, match=r"results\.json"):
        _ = read_results(tmp_path)


def test_a_missing_results_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ResultsSchemaError):
        _ = read_results(tmp_path)
