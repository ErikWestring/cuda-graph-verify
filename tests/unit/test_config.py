from pathlib import Path

import pytest

from cgeval.adapters.config import load_config
from cgeval.core.errors import ConfigError

_GOOD = """
[model]
p = 113
d_model = 128
n_heads = 4
d_mlp = 512
[optim]
lr = 1e-3
beta1 = 0.9
beta2 = 0.98
eps = 1e-8
weight_decay = 1.0
[run]
train_fraction = 0.3
n_steps = 200
metrics_every_steps = 10
flush_every_steps = 10
"""


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "c.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_good_config_maps_to_a_spec(tmp_path: Path) -> None:
    spec = load_config(_write(tmp_path, _GOOD)).to_spec()
    assert (spec.model.p, spec.n_steps, spec.optim.weight_decay) == (113, 200, 1.0)


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, _GOOD.replace("[run]", "[run]\nbogus = 1")))


def test_bad_value_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, _GOOD.replace("n_steps = 200", 'n_steps = "x"')))


def test_clashing_values_raise_config_error(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path, _GOOD.replace("n_heads = 4", "n_heads = 5")))
    with pytest.raises(ConfigError):
        cfg.to_spec()


def test_missing_file_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(tmp_path / "absent.toml")


def test_the_shipped_nanda_config_loads() -> None:
    spec = load_config(Path(__file__).parents[2] / "configs" / "nanda-113.toml").to_spec()
    assert (spec.model.p, spec.model.d_model, spec.n_steps) == (113, 128, 1000)
