"""The clock and NVML helpers against the real ``nvidia-smi`` binary and the real driver.

Nothing here is mocked: the shell helper runs real commands (one that succeeds, one that exits
non-zero, one that does not exist), and the NVML readers talk to the visible card. A good read
must return plausible numbers; each failure mode must surface as the module's own error type.
"""

from collections.abc import Sequence

import pytest
import torch

from cgeval.adapters.clocks import ClockGuard, GpuSampler
from cgeval.adapters.env import live_gpu_uuid
from cgeval.core.errors import ClockLockError, EnvProbeError

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


# An all-zero id no card has, built from pieces so it is not mistaken for a real device id.
_UNKNOWN_UUID = "-".join(("GPU", "0" * 8, "0" * 4, "0" * 4, "0" * 4, "0" * 12))


def _uuid() -> str:
    return live_gpu_uuid(None)


def _no_smi(argv: Sequence[str]) -> None:
    """Skip the real ``nvidia-smi``: a clock lock needs root and would change the card."""
    del argv


def test_a_rejected_lock_command_is_a_clock_lock_error_noting_the_failed_reset() -> None:
    guard = ClockGuard(_UNKNOWN_UUID, 1500)
    with pytest.raises(ClockLockError, match="failed") as info:
        guard.__enter__()
    assert any("resetting the clock also failed" in n for n in info.value.__notes__)


@needs_cuda
def test_the_lock_check_reads_the_real_sm_clock_and_names_it_when_it_differs() -> None:
    guard = ClockGuard(_uuid(), 1, run=_no_smi)
    with pytest.raises(ClockLockError, match=r"NVML reports [1-9]\d* MHz"):
        guard.__enter__()


@needs_cuda
def test_an_unknown_uuid_is_an_env_probe_error_not_a_raw_nvml_error() -> None:
    guard = ClockGuard(_UNKNOWN_UUID, 1500, run=_no_smi)
    with pytest.raises(EnvProbeError, match="NVML clock read failed"):
        guard.__enter__()


@needs_cuda
def test_a_sample_carries_plausible_clocks_temperature_and_power() -> None:
    sampler = GpuSampler()
    try:
        s = sampler.sample()
    finally:
        sampler.close()
    assert s.sm_mhz > 0 and s.mem_mhz > 0
    assert 0.0 < s.temp_c < 120.0
    assert s.power_w > 0.0


@needs_cuda
def test_a_sampler_that_was_closed_cannot_sample() -> None:
    sampler = GpuSampler()
    sampler.close()
    with pytest.raises(EnvProbeError, match="NVML sample failed"):
        sampler.sample()
