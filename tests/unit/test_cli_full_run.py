"""``cgeval full-run``: arguments reach the comparison and each trainer prints one line."""

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest

from cgeval.cli import main as cli
from cgeval.core.ports import BackendName
from cgeval.core.spec import RunSpec


def test_full_run_passes_the_named_trainers_and_prints_their_summaries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[tuple[Path, Sequence[BackendName]]] = []

    def fake(out_dir: Path, spec: RunSpec, trainers: Sequence[BackendName]) -> list[object]:
        seen.append((out_dir, trainers))
        return [SimpleNamespace(trainer=BackendName.CUDAGRAPH, summary="8 of 8 seeds grokked")]

    monkeypatch.setattr(cli, "compare_full_runs", fake)
    code = cli.app(["full-run", "--out", str(tmp_path), "--trainer", "cudagraph"])
    assert code == 0
    assert seen == [(tmp_path, (BackendName.CUDAGRAPH,))]
    assert "cudagraph: 8 of 8 seeds grokked" in capsys.readouterr().out
