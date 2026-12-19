"""``cgeval check-backend``: a good lane exits 0, a broken toy 1 naming it, bad refs 2."""

import json
import sys
import textwrap
from pathlib import Path

import pytest

from cgeval.cli.main import app

# The kit runs the Nanda model (about 4 s on one CPU core); the default 5 s leaves no room.
pytestmark = pytest.mark.timeout(30)

_BROKEN = textwrap.dedent(
    """
    from dataclasses import replace

    from cgeval.adapters.backends.eager import EagerBackend
    from cgeval.core.ports import BackendName


    class BrokenBackend(EagerBackend):
        def __init__(self, name, spec, split_seed):
            super().__init__(BackendName.CPU, spec, split_seed)

        def capabilities(self):
            return replace(super().capabilities(), n_seeds_max=0)
    """
)


def test_good_lane_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    assert app(["check-backend", "cpu"]) == 0
    assert "R9 PASS" in capsys.readouterr().out


def test_broken_toy_exits_one_naming_the_requirement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "broken_toy.py").write_text(_BROKEN)
    monkeypatch.setattr(sys, "path", list(sys.path))  # the run adds the cwd; undo it after
    monkeypatch.chdir(tmp_path)  # like a console script: the folder is not on sys.path
    monkeypatch.delitem(sys.modules, "broken_toy", raising=False)
    assert app(["check-backend", "broken_toy:BrokenBackend", "--json"]) == 1
    rows = json.loads(capsys.readouterr().out)
    assert [r["id"] for r in rows if r["outcome"] == "unmet"] == ["R2"]


@pytest.mark.parametrize("ref", ["no_such_lane", "no_such_module_xyz:Cls"])
def test_bad_reference_exits_two(ref: str) -> None:
    assert app(["check-backend", ref]) == 2
