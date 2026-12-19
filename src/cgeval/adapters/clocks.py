# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""ClockGuard (lock and always reset the SM clock), GpuSampler (NVML per-repeat samples).

The guard shells out to ``nvidia-smi`` (locking clocks needs it and root); the sampler reads NVML.
Both address the card by torch's device UUID, so neither can touch a GPU the run did not pick.
"""

import signal
import subprocess
import threading
from collections.abc import Callable, Sequence
from types import FrameType, TracebackType

import pynvml

from cgeval.adapters.env import nvml_handle
from cgeval.core.errors import ClockLockError, EnvProbeError
from cgeval.core.perf import ClockSample, ThrottleReason

__all__ = ["ClockGuard", "GpuSampler", "throttle_reasons"]

_NVML_BIT: dict[ThrottleReason, int] = {
    ThrottleReason.SW_POWER_CAP: pynvml.nvmlClocksThrottleReasonSwPowerCap,
    ThrottleReason.HW_SLOWDOWN: pynvml.nvmlClocksThrottleReasonHwSlowdown,
    ThrottleReason.SW_THERMAL: pynvml.nvmlClocksThrottleReasonSwThermalSlowdown,
    ThrottleReason.HW_THERMAL: pynvml.nvmlClocksThrottleReasonHwThermalSlowdown,
    ThrottleReason.HW_POWER_BRAKE: pynvml.nvmlClocksThrottleReasonHwPowerBrakeSlowdown,
}
_SMI_TIMEOUT_S = 30.0
_LOCK_TOLERANCE_MHZ = 15  # the SM clock moves in 15 MHz steps on Ada

type SmiRunner = Callable[[Sequence[str]], None]


def throttle_reasons(mask: int) -> frozenset[ThrottleReason]:
    """The throttle reasons set in an NVML bitmask (idle and application-clock bits are not one)."""
    return frozenset(reason for reason, bit in _NVML_BIT.items() if mask & bit)


def _run_smi(argv: Sequence[str]) -> None:
    try:
        subprocess.run(argv, check=True, capture_output=True, text=True, timeout=_SMI_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as err:
        raise ClockLockError(f"{' '.join(argv)} failed: {err}") from err


def _exit_on_signal(signum: int, _frame: FrameType | None) -> None:
    raise SystemExit(128 + signum)


def _catch_sigterm() -> bool:
    """Make a default SIGTERM unwind the stack, so ``__exit__`` runs; True if installed.

    Only the main thread may set a handler, and a handler the application set is left alone.
    """
    if threading.current_thread() is not threading.main_thread():
        return False
    if signal.getsignal(signal.SIGTERM) != signal.SIG_DFL:
        return False
    _ = signal.signal(signal.SIGTERM, _exit_on_signal)
    return True


def _read_sm_mhz(gpu_uuid: str) -> int:  # gpu-only
    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
        return int(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM))
    except pynvml.NVMLError as err:
        raise EnvProbeError(f"NVML clock read failed for {gpu_uuid}: {err}") from err
    finally:
        pynvml.nvmlShutdown()


class ClockGuard:
    """Context manager that locks the SM clock to ``sm_mhz`` and resets it on exit or SIGTERM."""

    def __init__(
        self,
        gpu_uuid: str,
        sm_mhz: int,
        run: SmiRunner = _run_smi,
        read_sm_mhz: Callable[[str], int] = _read_sm_mhz,
    ) -> None:
        """Bind the card by UUID and the clock.

        ``run`` executes one ``nvidia-smi`` command; ``read_sm_mhz`` reads the card's current SM
        clock from NVML, so the lock is checked and not taken on the caller's word.
        """
        if sm_mhz <= 0:
            raise ClockLockError(f"sm_mhz must be positive, got {sm_mhz}")
        self._uuid = gpu_uuid
        self._mhz = sm_mhz
        self._run = run
        self._read = read_sm_mhz
        self._caught_sigterm = False

    def __enter__(self) -> "ClockGuard":
        """Lock the clock and check NVML reports it; ``ClockLockError`` if not.

        Any failure once the lock command was issued (a timeout that still applied it, an NVML
        read error, a mismatch) releases the lock before the error propagates.
        """
        self._caught_sigterm = _catch_sigterm()
        try:
            self._run(["nvidia-smi", "-i", self._uuid, "-lgc", f"{self._mhz},{self._mhz}"])
            observed = self._read(self._uuid)
            if abs(observed - self._mhz) > _LOCK_TOLERANCE_MHZ:
                raise ClockLockError(
                    f"asked for a {self._mhz} MHz SM lock but NVML reports {observed} MHz"
                )
        except BaseException as err:
            self._reset_after(err)
            raise
        return self

    def _reset_after(self, err: BaseException) -> None:
        """Release the lock after a failed enter; a failing reset is noted on ``err``."""
        try:
            self._run(["nvidia-smi", "-i", self._uuid, "-rgc"])
        except Exception as reset_err:  # attached to err, which propagates
            err.add_note(f"resetting the clock also failed: {reset_err!r}")
        finally:
            self._release_sigterm()

    def _release_sigterm(self) -> None:
        if self._caught_sigterm:
            _ = signal.signal(signal.SIGTERM, signal.SIG_DFL)
            self._caught_sigterm = False

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Reset the clock whatever happened inside the block."""
        try:
            self._run(["nvidia-smi", "-i", self._uuid, "-rgc"])
        finally:
            self._release_sigterm()


class GpuSampler:
    """Reads one ``ClockSample`` from NVML for the card torch calls ``cuda:<torch_device>``."""

    def __init__(self, torch_device: int | None = None) -> None:
        """Initialise NVML (``None``: torch's current device); call ``close`` when done."""
        try:
            pynvml.nvmlInit()
        except pynvml.NVMLError as err:
            raise EnvProbeError(f"NVML is unavailable (no NVIDIA driver?): {err}") from err
        try:
            self._handle = nvml_handle(torch_device)
        except EnvProbeError:
            pynvml.nvmlShutdown()
            raise

    def sample(self) -> ClockSample:  # gpu-only
        """Clocks, temperature, power and throttle reasons right now."""
        h = self._handle
        try:
            return ClockSample(
                sm_mhz=pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM),
                mem_mhz=pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM),
                temp_c=float(pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)),
                power_w=pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0,
                reasons=throttle_reasons(int(pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(h))),
            )
        except pynvml.NVMLError as err:
            raise EnvProbeError(f"NVML sample failed: {err}") from err

    def close(self) -> None:  # gpu-only
        """Shut NVML down."""
        pynvml.nvmlShutdown()
