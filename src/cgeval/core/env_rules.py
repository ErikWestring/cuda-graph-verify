"""The environment a run was measured in, and the S0 rules that decide it is fit to measure in.

``preflight_problems`` is a pure function over a fabricated or captured ``EnvRecord``, so S0 is
tested on the CPU. Each problem names the failing condition, what it expected and what it found.
"""

from dataclasses import dataclass
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "FIX_TEXT",
    "EnvPin",
    "EnvRecord",
    "PreflightCheck",
    "PreflightProblem",
    "preflight_problems",
]


class PreflightCheck(Enum):
    """The S0 conditions, one member per rule."""

    TORCH_VERSION = "torch_version"
    DRIVER_MAJOR = "driver_major"
    GPU_NAME = "gpu_name"
    CUBLAS_WORKSPACE = "cublas_workspace"
    DETERMINISTIC = "deterministic_algorithms"
    TF32_OFF = "tf32_off"
    CLOCKS_LOCKED = "clocks_locked"
    GPU_EXCLUSIVE = "gpu_exclusive"


FIX_TEXT: dict[PreflightCheck, str] = {
    PreflightCheck.TORCH_VERSION: "install the pinned torch with `uv sync --locked`",
    PreflightCheck.DRIVER_MAJOR: "update the NVIDIA driver to the pinned major or newer",
    PreflightCheck.GPU_NAME: "run on the pinned GPU model (set CUDA_VISIBLE_DEVICES to it)",
    PreflightCheck.CUBLAS_WORKSPACE: "export CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting",
    PreflightCheck.DETERMINISTIC: "call torch.use_deterministic_algorithms(True)",
    PreflightCheck.TF32_OFF: "set allow_tf32 to False for matmul and cuDNN",
    PreflightCheck.CLOCKS_LOCKED: "run `certify --gpu --sm-mhz N` as root to lock the SM clock",
    PreflightCheck.GPU_EXCLUSIVE: "stop the other compute processes on this GPU, then rerun",
}


@dataclass(frozen=True)
class EnvPin:
    """The lock S0 compares an ``EnvRecord`` against."""

    torch_version: str
    driver_major_min: int
    gpu_name: str = "NVIDIA GeForce RTX 4090"
    cublas_workspace: str = ":4096:8"
    waived: frozenset[PreflightCheck] = frozenset()  # conditions the caller chose to skip


class EnvRecord(BaseModel):
    """Where and how a run was measured; written to ``env.json`` and embedded in the results."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    gpu_name: str = Field(min_length=1)
    gpu_uuid_hash: str = Field(min_length=1)  # the card's UUID is never persisted, only this hash
    driver_version: str = Field(min_length=1)
    cuda_version: str = Field(min_length=1)
    torch_version: str = Field(min_length=1)
    cublas_workspace: str
    deterministic_algorithms: bool
    tf32_matmul: bool
    tf32_cudnn: bool
    cpu_model: str = Field(min_length=1)
    threads: int = Field(gt=0)
    python_version: str = Field(min_length=1)
    git_commit: str = Field(min_length=1)
    clocks_locked: bool
    other_compute_pids: tuple[int, ...]


class PreflightProblem(BaseModel):
    """One failed S0 condition."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    check: PreflightCheck
    expected: str
    found: str


def _driver_major(driver_version: str) -> int:
    head = driver_version.split(".", maxsplit=1)[0]
    return int(head) if head.isdigit() else -1


def preflight_problems(env: EnvRecord, pin: EnvPin) -> list[PreflightProblem]:
    """Return every S0 condition ``env`` violates against ``pin``; empty means fit to measure."""
    problems: list[PreflightProblem] = []

    def need(check: PreflightCheck, ok: bool, expected: str, found: str) -> None:
        if not ok and check not in pin.waived:
            problems.append(
                PreflightProblem(check=check, expected=expected, found=found or "(unset)")
            )

    need(
        PreflightCheck.TORCH_VERSION,
        env.torch_version == pin.torch_version,
        pin.torch_version,
        env.torch_version,
    )
    need(
        PreflightCheck.DRIVER_MAJOR,
        _driver_major(env.driver_version) >= pin.driver_major_min,
        f"driver major >= {pin.driver_major_min}",
        env.driver_version,
    )
    need(PreflightCheck.GPU_NAME, env.gpu_name == pin.gpu_name, pin.gpu_name, env.gpu_name)
    need(
        PreflightCheck.CUBLAS_WORKSPACE,
        env.cublas_workspace == pin.cublas_workspace,
        pin.cublas_workspace,
        env.cublas_workspace,
    )
    need(
        PreflightCheck.DETERMINISTIC,
        env.deterministic_algorithms,
        "deterministic algorithms on",
        "off",
    )
    need(
        PreflightCheck.TF32_OFF,
        not (env.tf32_matmul or env.tf32_cudnn),
        "TF32 off for matmul and cuDNN",
        f"matmul={env.tf32_matmul} cudnn={env.tf32_cudnn}",
    )
    need(PreflightCheck.CLOCKS_LOCKED, env.clocks_locked, "SM clock locked", "unlocked")
    need(
        PreflightCheck.GPU_EXCLUSIVE,
        not env.other_compute_pids,
        "no other compute process on the GPU",
        f"pids {list(env.other_compute_pids)}",
    )
    return problems
