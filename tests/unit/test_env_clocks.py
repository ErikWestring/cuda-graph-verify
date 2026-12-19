import hashlib
import os
import signal
from collections.abc import Callable, Sequence
from types import SimpleNamespace

import pynvml
import pytest
import torch

from cgeval.adapters._src_gpu_preflight import torch_index_for
from cgeval.adapters.clocks import ClockGuard, GpuSampler, throttle_reasons
from cgeval.adapters.env import capture_env, pin_determinism, precision_scope
from cgeval.core.errors import ClockLockError
from cgeval.core.perf import ThrottleReason

_needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the 4090")


def _the_4090() -> int | None:
    """The 4090's torch index by name, never device 0 by default; None on a CPU-only host."""
    return torch_index_for("4090") if torch.cuda.is_available() else None


def test_the_throttle_mask_maps_to_reasons_and_ignores_idle_bits() -> None:
    mask = pynvml.nvmlClocksThrottleReasonSwPowerCap | pynvml.nvmlClocksThrottleReasonGpuIdle
    assert throttle_reasons(mask) == {ThrottleReason.SW_POWER_CAP}
    assert throttle_reasons(0) == frozenset()


def test_the_guard_locks_on_enter_and_resets_even_when_the_block_raises() -> None:
    calls: list[Sequence[str]] = []
    with (
        pytest.raises(RuntimeError, match="inside"),
        ClockGuard("GPU-x", 2100, run=calls.append, read_sm_mhz=lambda _uuid: 2100),
    ):
        raise RuntimeError("inside")
    assert calls[0][-2:] == ["-lgc", "2100,2100"]
    assert calls[1][-1] == "-rgc"


def test_the_guard_fails_and_releases_the_lock_when_nvml_does_not_see_it() -> None:
    calls: list[Sequence[str]] = []
    guard = ClockGuard("GPU-x", 2100, run=calls.append, read_sm_mhz=lambda _uuid: 1500)
    with pytest.raises(ClockLockError, match="NVML reports 1500 MHz"), guard:
        pytest.fail("the block must not run on an unverified lock")
    assert calls[-1][-1] == "-rgc"


def test_the_guard_releases_the_lock_when_the_nvml_read_raises() -> None:
    calls: list[Sequence[str]] = []

    def broken_read(_uuid: str) -> int:
        raise OSError("nvml gone")

    guard = ClockGuard("GPU-x", 2100, run=calls.append, read_sm_mhz=broken_read)
    with pytest.raises(OSError, match="nvml gone"), guard:
        pytest.fail("the block must not run when the lock cannot be read")
    assert calls[-1][-1] == "-rgc"


def test_a_failing_reset_does_not_mask_the_lock_error() -> None:
    def run(cmd: Sequence[str]) -> None:
        if cmd[-1] == "-rgc":
            raise OSError("reset failed")

    guard = ClockGuard("GPU-x", 2100, run=run, read_sm_mhz=lambda _uuid: 1500)
    with pytest.raises(ClockLockError) as info, guard:
        pytest.fail("unreachable")
    assert any("reset failed" in note for note in info.value.__notes__)


def test_the_guard_holds_the_lock_in_the_block_and_resets_on_normal_exit() -> None:
    calls: list[Sequence[str]] = []
    with ClockGuard("GPU-x", 2100, run=calls.append, read_sm_mhz=lambda _uuid: 2105):
        assert [c[-1] for c in calls] == ["2100,2100"]
    assert [c[-1] for c in calls] == ["2100,2100", "-rgc"]


def test_sigterm_inside_the_block_still_resets_the_clock() -> None:
    calls: list[Sequence[str]] = []
    before = signal.getsignal(signal.SIGTERM)
    with (
        pytest.raises(SystemExit) as info,
        ClockGuard("GPU-x", 2100, run=calls.append, read_sm_mhz=lambda _uuid: 2100),
    ):
        signal.raise_signal(signal.SIGTERM)
    assert info.value.code == 128 + signal.SIGTERM
    assert calls[-1][-1] == "-rgc"
    assert signal.getsignal(signal.SIGTERM) == before


@pytest.mark.parametrize("mhz", [0, -1])
def test_the_guard_refuses_a_non_positive_clock_before_any_command(mhz: int) -> None:
    calls: list[Sequence[str]] = []
    with pytest.raises(ClockLockError, match="sm_mhz must be positive"):
        ClockGuard("GPU-x", mhz, run=calls.append, read_sm_mhz=lambda _uuid: 2100)
    assert calls == []


def _returns(value: object) -> Callable[..., object]:
    def fake(*_args: object) -> object:
        return value

    return fake


def test_capture_env_hashes_the_uuid_and_drops_its_own_pid(monkeypatch: pytest.MonkeyPatch) -> None:
    procs = [SimpleNamespace(pid=os.getpid()), SimpleNamespace(pid=4242)]
    monkeypatch.setattr(torch.cuda, "is_available", _returns(True))
    monkeypatch.setattr("cgeval.adapters.env.nvml_handle", _returns("handle"))
    for name, value in {
        "nvmlInit": None,
        "nvmlShutdown": None,
        "nvmlDeviceGetComputeRunningProcesses": procs,
        "nvmlDeviceGetName": "NVIDIA GeForce RTX 4090",
        "nvmlDeviceGetUUID": "GPU-secret",
        "nvmlSystemGetDriverVersion": "560.1",
    }.items():
        monkeypatch.setattr(pynvml, name, _returns(value))
    env = capture_env(clocks_locked=False)
    assert env.gpu_uuid_hash == hashlib.sha256(b"GPU-secret").hexdigest()[:16]
    assert "GPU-secret" not in env.model_dump_json()
    assert env.other_compute_pids == (4242,)


def test_precision_scope_restores_the_matmul_precision() -> None:
    before = torch.get_float32_matmul_precision()
    with precision_scope():
        torch.set_float32_matmul_precision("medium" if before == "highest" else "highest")
    assert torch.get_float32_matmul_precision() == before


def test_pin_determinism_sets_what_preflight_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        with precision_scope():
            pin_determinism()
            assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
            assert torch.are_deterministic_algorithms_enabled()
            assert not torch.backends.cudnn.allow_tf32
    finally:
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)


def test_capture_env_fills_every_field_and_keeps_the_callers_lock_flag() -> None:
    env = capture_env(clocks_locked=True, torch_device=_the_4090())
    assert env.clocks_locked and env.threads > 0 and env.torch_version
    assert env.tf32_matmul is torch.backends.cuda.matmul.allow_tf32


@_needs_gpu
def test_the_sampler_reads_a_valid_sample_from_the_card_torch_uses() -> None:
    sampler = GpuSampler(_the_4090())
    try:
        sample = sampler.sample()
    finally:
        sampler.close()
    assert sample.sm_mhz > 0 and sample.power_w >= 0
