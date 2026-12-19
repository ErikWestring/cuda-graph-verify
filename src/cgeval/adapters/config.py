"""The run config: a TOML file validated into ``ConfigV1`` and mapped to a ``RunSpec``.

Unknown keys and bad values raise ``ConfigError``; nothing is defaulted silently.
"""

import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from cgeval.core.errors import ConfigError, SpecError
from cgeval.core.spec import Depth, ModelSpec, OptimSpec, RunSpec

__all__ = ["ConfigV1", "load_config"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _ModelCfg(_Strict):
    p: int
    d_model: int
    n_heads: int
    d_mlp: int
    n_ctx: int = 3
    depth: Depth = Depth.ONE


class _OptimCfg(_Strict):
    lr: float
    beta1: float
    beta2: float
    eps: float
    weight_decay: float
    wd_spike_multiplier: float = 1.0


class _RunCfg(_Strict):
    train_fraction: float
    n_steps: int
    metrics_every_steps: int
    flush_every_steps: int
    n_seeds: int = 16
    trainers: tuple[str, ...] = ()  # trainers to grade: names or module:Class; --trainer overrides


class ConfigV1(_Strict):
    """The ``[model]``, ``[optim]`` and ``[run]`` tables of a run config."""

    model: _ModelCfg
    optim: _OptimCfg
    run: _RunCfg

    @property
    def trainers(self) -> tuple[str, ...]:
        """The ``[run] trainers`` refs; empty means every trainer the mode runs."""
        return self.run.trainers

    def to_spec(self) -> RunSpec:
        """Return the ``RunSpec`` this config describes; ``ConfigError`` if its values clash."""
        try:
            return RunSpec(
                model=ModelSpec(**self.model.model_dump()),
                optim=OptimSpec(**self.optim.model_dump()),
                **self.run.model_dump(exclude={"trainers"}),
            )
        except SpecError as err:
            raise ConfigError(str(err)) from err


def load_config(path: Path) -> ConfigV1:
    """Parse and validate the TOML file at ``path``."""
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        return ConfigV1.model_validate(raw)
    except (OSError, tomllib.TOMLDecodeError, ValidationError) as err:
        raise ConfigError(f"{path}: {err}") from err
