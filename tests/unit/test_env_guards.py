"""env probes' failure paths: no CUDA, no cpuinfo model line, an empty git answer, an NVML error."""

from pathlib import Path

import pynvml
import pytest
import torch

from cgeval.adapters import env
from cgeval.core.errors import EnvProbeError


def _no_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_the_nvml_handle_of_a_box_without_cuda_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_cuda(monkeypatch)
    with pytest.raises(EnvProbeError, match="no CUDA device"):
        _ = env.nvml_handle()


def test_a_cpuinfo_without_a_model_line_falls_back_to_the_platform(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def _cpuinfo(_self: Path) -> str:
        return "vendor_id : X\n"

    _no_cuda(monkeypatch)
    monkeypatch.setattr(Path, "read_text", _cpuinfo)
    monkeypatch.setattr("platform.processor", lambda: "")
    assert env.capture_env(clocks_locked=False).cpu_model == "unknown"
    del tmp_path


def test_an_empty_git_head_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    def _empty(*_args: str) -> str:
        return ""

    monkeypatch.setattr(env, "_git", _empty)
    assert env.git_commit() == "unknown"


def test_an_nvml_error_is_an_env_probe_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(pynvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlShutdown", lambda: None)

    def _boom(_index: object) -> object:
        raise pynvml.NVMLError(pynvml.NVML_ERROR_UNKNOWN)

    monkeypatch.setattr(env, "nvml_handle", _boom)
    with pytest.raises(EnvProbeError, match="NVML probe failed"):
        _ = env.capture_env(clocks_locked=False)
