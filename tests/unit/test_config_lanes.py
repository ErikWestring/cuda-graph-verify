"""``[run] trainers`` in the TOML picks the trainers to grade; ``--trainer`` overrides it."""

from pathlib import Path
from typing import cast

import pytest

from cgeval.adapters.config import load_config
from cgeval.app.selection import Selection
from cgeval.cli import main as cli_main
from cgeval.cli.main import app
from cgeval.core.errors import ConfigError
from cgeval.core.ports import BackendName
from cgeval.core.results_schema import ResultsV2

_BASE = """
[model]
p = 17
d_model = 32
n_heads = 4
d_mlp = 64
[optim]
lr = 1e-3
beta1 = 0.9
beta2 = 0.98
eps = 1e-8
weight_decay = 1.0
[run]
train_fraction = 0.3
n_steps = 5
metrics_every_steps = 5
flush_every_steps = 5
"""


def _write(tmp_path: Path, lanes_line: str) -> Path:
    path = tmp_path / "c.toml"
    path.write_text(_BASE + lanes_line, encoding="utf-8")
    return path


def _capture_selection(monkeypatch: pytest.MonkeyPatch) -> list[Selection]:
    seen: list[Selection] = []

    def _cpu(*args: object) -> ResultsV2:
        seen.append(cast("Selection", args[4]))
        return ResultsV2.model_construct(verdicts=(), op_checks=())

    monkeypatch.setattr(cli_main, "certify_cpu", _cpu)
    return seen


def test_lanes_are_read_from_the_run_table(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path, 'trainers = ["cpu", "eager_gpu"]\n'))
    assert cfg.trainers == ("cpu", "eager_gpu")
    assert cfg.to_spec().n_steps == 5


def test_no_lanes_key_means_no_selection(tmp_path: Path) -> None:
    assert load_config(_write(tmp_path, "")).trainers == ()


def test_a_non_list_lanes_value_is_a_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, "trainers = 3\n"))


def test_the_config_lanes_reach_the_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _capture_selection(monkeypatch)
    config = _write(tmp_path, 'trainers = ["eager_gpu"]\n')
    assert app(["certify", "--cpu", "--config", str(config), "--out", str(tmp_path / "o")]) == 0
    assert seen[0].lanes == (BackendName("eager_gpu"),)


def test_the_cli_lane_overrides_the_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _capture_selection(monkeypatch)
    config = _write(tmp_path, 'trainers = ["eager_gpu"]\n')
    argv = ["certify", "--cpu", "--config", str(config), "--trainer", "cpu", "--out", str(tmp_path)]
    assert app(argv) == 0
    assert seen[0].lanes == (BackendName("cpu"),)


def test_an_unknown_lane_in_the_config_fails_loudly_listing_the_lanes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write(tmp_path, 'trainers = ["no_such_lane"]\n')
    code = app(["certify", "--cpu", "--config", str(config), "--out", str(tmp_path / "o")])
    assert code != 0
    err = capsys.readouterr().err
    assert "no_such_lane" in err
    assert "available" in err
