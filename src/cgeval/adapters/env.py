# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Capture_env() -> EnvRecord (torch flags, NVML, git commit), precision_scope() context manager.

``capture_env`` reads the facts S0 judges. The GPU is found through torch's device UUID, so the
NVML handle is the same card torch uses whatever ``CUDA_VISIBLE_DEVICES`` says. A box without CUDA
yields an honest record ("none") that S0 then fails against the pin, never a made-up GPU.
"""

import hashlib
import os
import platform
import subprocess
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import pynvml
import torch

from cgeval.core.env_rules import EnvRecord
from cgeval.core.errors import EnvProbeError

__all__ = ["capture_env", "git_commit", "nvml_handle", "pin_determinism", "precision_scope"]

_NO_GPU = "none (no CUDA device)"
_GIT_TIMEOUT_S = 10.0


@contextmanager
def precision_scope() -> Generator[None]:
    """Restore the process-wide matmul precision and determinism flag on exit."""
    precision = torch.get_float32_matmul_precision()
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(precision)
        torch.use_deterministic_algorithms(deterministic)


def pin_determinism() -> None:
    """Set the process flags S0 demands: cuBLAS workspace, deterministic kernels, TF32 off."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def nvml_handle(torch_device: int | None = None) -> object:
    """The NVML handle of the card torch calls ``cuda:<torch_device>``, matched by UUID.

    ``None`` means torch's current device, the one a bare ``"cuda"`` tensor lands on (the GPU
    certify run sets it to the 4090). NVML must already be initialised. Raises
    ``EnvProbeError`` if CUDA is unavailable.
    """
    if not torch.cuda.is_available():
        raise EnvProbeError("no CUDA device is visible to torch")
    index = torch.cuda.current_device() if torch_device is None else torch_device
    uuid = str(torch.cuda.get_device_properties(index).uuid)
    return pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{uuid}")


def _cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", maxsplit=1)[1].strip()
    return platform.processor() or "unknown"


def _git(*args: str) -> str:
    """``git args`` run in this package's own directory, so the caller's cwd never decides."""
    done = subprocess.run(
        ["git", *args],
        cwd=Path(__file__).resolve().parent,
        capture_output=True,
        text=True,
        check=True,
        timeout=_GIT_TIMEOUT_S,
    )
    return done.stdout.strip()


def git_commit() -> str:
    """The cgeval checkout's HEAD sha, ``-dirty`` when tracked files differ; ``unknown`` off git."""
    try:
        sha = _git("rev-parse", "HEAD")
        changed = _git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if not sha:
        return "unknown"
    return f"{sha}-dirty" if changed else sha


def _gpu_facts(torch_device: int | None) -> tuple[str, str, str, tuple[int, ...]]:
    """GPU name, UUID, driver version and the PIDs of other compute processes on the card."""
    if not torch.cuda.is_available():
        return _NO_GPU, _NO_GPU, _NO_GPU, ()
    pynvml.nvmlInit()
    try:
        handle = nvml_handle(torch_device)
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
        others = tuple(sorted(p.pid for p in procs if p.pid != os.getpid()))
        return (
            str(pynvml.nvmlDeviceGetName(handle)),
            str(pynvml.nvmlDeviceGetUUID(handle)),
            str(pynvml.nvmlSystemGetDriverVersion()),
            others,
        )
    except pynvml.NVMLError as err:
        raise EnvProbeError(f"NVML probe failed: {err}") from err
    finally:
        pynvml.nvmlShutdown()


def live_gpu_uuid(torch_device: int | None = None) -> str:
    """The card's real UUID, for NVML calls only; never written to a record."""
    return _gpu_facts(torch_device)[1]


def capture_env(clocks_locked: bool, torch_device: int | None = None) -> EnvRecord:
    """Read the environment a run is measured in.

    ``clocks_locked`` is what the caller's ``ClockGuard`` did: NVML cannot say whether a lock is
    held, so the record takes the caller's word and S0 checks it against the pin.
    """
    name, uuid, driver, others = _gpu_facts(torch_device)
    return EnvRecord(
        gpu_name=name,
        gpu_uuid_hash=hashlib.sha256(uuid.encode()).hexdigest()[:16],
        driver_version=driver,
        cuda_version=torch.version.cuda or "none",
        torch_version=str(torch.__version__),
        cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        tf32_matmul=bool(torch.backends.cuda.matmul.allow_tf32),
        tf32_cudnn=bool(torch.backends.cudnn.allow_tf32),
        cpu_model=_cpu_model(),
        threads=torch.get_num_threads(),
        python_version=platform.python_version(),
        git_commit=git_commit(),
        clocks_locked=clocks_locked,
        other_compute_pids=others,
    )
