"""On a machine without the 4090 the CLI prints one usage line, not a traceback."""

import pytest
import torch

from cgeval.app import api
from cgeval.cli import main as cli
from cgeval.core.errors import UsageError


def _no_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_certify_gpu_without_a_4090_names_expected_and_found(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _no_cuda(monkeypatch)
    assert cli.app(["certify", "--gpu", "--stage", "S0"]) == 2
    err = capsys.readouterr().err
    assert "needs an RTX 4090; found no CUDA device" in err
    assert "Traceback" not in err


def test_certify_gpu_lists_the_devices_it_did_find(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

    def _name(_index: int) -> str:
        return "Some Other GPU"

    monkeypatch.setattr(torch.cuda, "get_device_name", _name)
    with pytest.raises(UsageError, match="found \\['Some Other GPU'\\]"):
        api._gpu_index()


def test_bench_without_cuda_is_a_usage_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def _boom(_settings: object) -> None:
        raise RuntimeError("No CUDA GPUs are available")

    _no_cuda(monkeypatch)
    monkeypatch.setattr(cli, "run_bench", _boom)
    assert cli.app(["bench", "cudagraph"]) == 2
    assert "no CUDA GPU is visible" in capsys.readouterr().err


def test_bench_reraises_a_runtime_error_when_cuda_is_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _boom(_settings: object) -> None:
        raise RuntimeError("real failure")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cli, "run_bench", _boom)
    with pytest.raises(RuntimeError, match="real failure"):
        cli.app(["bench", "cudagraph"])
