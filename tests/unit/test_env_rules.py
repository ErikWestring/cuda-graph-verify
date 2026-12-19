import pytest
from pydantic import ValidationError

from cgeval.core.env_rules import FIX_TEXT, EnvPin, EnvRecord, PreflightCheck, preflight_problems

_PIN = EnvPin(torch_version="2.15.0", driver_major_min=570)


def test_every_preflight_check_has_fix_text() -> None:
    assert set(FIX_TEXT) == set(PreflightCheck)
    assert all(FIX_TEXT.values())


def _env(**overrides: object) -> EnvRecord:
    fields: dict[str, object] = {
        "gpu_name": "NVIDIA GeForce RTX 4090",
        "gpu_uuid_hash": "GPU-1",
        "driver_version": "575.51.03",
        "cuda_version": "12.8",
        "torch_version": "2.15.0",
        "cublas_workspace": ":4096:8",
        "deterministic_algorithms": True,
        "tf32_matmul": False,
        "tf32_cudnn": False,
        "cpu_model": "cpu",
        "threads": 8,
        "python_version": "3.12.3",
        "git_commit": "abc1234",
        "clocks_locked": True,
        "other_compute_pids": (),
    }
    fields.update(overrides)
    return EnvRecord.model_validate(fields)


def test_a_matching_record_has_no_problems() -> None:
    assert preflight_problems(_env(), _PIN) == []


@pytest.mark.parametrize(
    ("override", "check"),
    [
        ({"torch_version": "2.14.0"}, PreflightCheck.TORCH_VERSION),
        ({"driver_version": "550.1"}, PreflightCheck.DRIVER_MAJOR),
        ({"driver_version": "unknown"}, PreflightCheck.DRIVER_MAJOR),
        ({"gpu_name": "NVIDIA GeForce RTX 3080"}, PreflightCheck.GPU_NAME),
        ({"cublas_workspace": ""}, PreflightCheck.CUBLAS_WORKSPACE),
        ({"deterministic_algorithms": False}, PreflightCheck.DETERMINISTIC),
        ({"tf32_matmul": True}, PreflightCheck.TF32_OFF),
        ({"tf32_cudnn": True}, PreflightCheck.TF32_OFF),
        ({"clocks_locked": False}, PreflightCheck.CLOCKS_LOCKED),
        ({"other_compute_pids": (4242,)}, PreflightCheck.GPU_EXCLUSIVE),
    ],
)
def test_each_violation_names_its_check(override: dict[str, object], check: PreflightCheck) -> None:
    problems = preflight_problems(_env(**override), _PIN)
    assert [p.check for p in problems] == [check]
    assert problems[0].expected and problems[0].found


def test_every_violation_is_reported_not_just_the_first() -> None:
    env = _env(clocks_locked=False, tf32_matmul=True, torch_version="1.0")
    assert {p.check for p in preflight_problems(env, _PIN)} == {
        PreflightCheck.CLOCKS_LOCKED,
        PreflightCheck.TF32_OFF,
        PreflightCheck.TORCH_VERSION,
    }


def test_a_waived_check_is_skipped_and_the_others_still_fire() -> None:
    pin = EnvPin(
        torch_version="2.15.0",
        driver_major_min=570,
        waived=frozenset({PreflightCheck.CLOCKS_LOCKED, PreflightCheck.GPU_EXCLUSIVE}),
    )
    env = _env(clocks_locked=False, other_compute_pids=(7,), tf32_matmul=True)
    assert [p.check for p in preflight_problems(env, pin)] == [PreflightCheck.TF32_OFF]


def test_the_record_refuses_unknown_fields_and_empty_values() -> None:
    with pytest.raises(ValidationError):
        _env(surprise=1)
    with pytest.raises(ValidationError):
        _env(threads=0)
