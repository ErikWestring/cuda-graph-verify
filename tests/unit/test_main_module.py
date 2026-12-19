"""``python -m cgeval`` runs the same Typer app as the console script."""

import runpy
import sys

import pytest


def test_python_dash_m_cgeval_prints_help_and_exits_zero(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["cgeval", "--help"])
    with pytest.raises(SystemExit) as stopped:
        _ = runpy.run_module("cgeval", run_name="__main__")
    assert stopped.value.code == 0
    assert "usage: cgeval" in capsys.readouterr().out
