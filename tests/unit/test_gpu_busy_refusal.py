"""A certification run refuses a card another process computes on, unless told otherwise."""

from types import SimpleNamespace

import pynvml
import pytest
import torch

from cgeval.adapters import _src_gpu_preflight as preflight

_OTHER_PID = 1


def _yes() -> bool:
    return True


def _one() -> int:
    return 1


def _nothing() -> None:
    return None


def _card_name(_index: int) -> str:
    return "fake card"


def _handle(_index: int) -> object:
    return object()


def _other_processes(_handle: object) -> list[SimpleNamespace]:
    return [SimpleNamespace(pid=_OTHER_PID, usedGpuMemory=512 << 20)]


def _card_with_one_other_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", _yes)
    monkeypatch.setattr(torch.cuda, "device_count", _one)
    monkeypatch.setattr(torch.cuda, "get_device_name", _card_name)
    monkeypatch.setattr(pynvml, "nvmlInit", _nothing)
    monkeypatch.setattr(pynvml, "nvmlShutdown", _nothing)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetComputeRunningProcesses", _other_processes)
    monkeypatch.setattr(preflight, "_nvml_handle", _handle)


def test_a_busy_card_is_refused_and_the_process_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    _card_with_one_other_process(monkeypatch)
    monkeypatch.delenv("ALLOW_BUSY_GPU", raising=False)
    with pytest.raises(preflight.GPUBusyError, match=r"pid 1 \(512 MiB\)"):
        preflight.assert_gpu_clean(0)


def test_allow_busy_gpu_lets_the_run_share_the_card(monkeypatch: pytest.MonkeyPatch) -> None:
    _card_with_one_other_process(monkeypatch)
    monkeypatch.setenv("ALLOW_BUSY_GPU", "1")
    preflight.assert_gpu_clean(0)
