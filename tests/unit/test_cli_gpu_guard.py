"""A command that cannot use a GPU says so in one line and exits with its own code."""

import argparse

import pytest
import torch

from cgeval.adapters._src_gpu_preflight import GPUBusyError
from cgeval.cli import main


@pytest.fixture
def no_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.mark.usefixtures("no_gpu")
@pytest.mark.parametrize(
    "argv", [["demo-canary", "--gpu"], ["check-backend", "cpu", "--device", "cuda"]]
)
def test_a_gpu_command_without_a_gpu_is_refused_in_one_line(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main.app(argv) == 2

    err = capsys.readouterr().err
    assert "needs a CUDA GPU and none is visible" in err
    assert "Traceback" not in err


def test_a_busy_gpu_is_reported_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def busy(args: argparse.Namespace) -> int:
        del args
        raise GPUBusyError("cuda:0 is busy")

    monkeypatch.setattr(main, "_dispatch", busy)

    assert main.app(["backends"]) == 1
    assert capsys.readouterr().err == "cgeval: error: cuda:0 is busy\n"
