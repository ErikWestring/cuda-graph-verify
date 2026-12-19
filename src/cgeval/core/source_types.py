"""Structural types named like the source's config classes, so the verbatim excerpts type-check.

The ``_src_*`` excerpts annotate with the reference trainer's names (``ModelConfig``,
``TaskConfig``, ...). Their headers import these Protocols under those names for the type checker
only; at runtime the annotations are never evaluated (``from __future__ import annotations``).
Each Protocol lists only the attributes the pasted lines read, so the new classes that remap the
excerpts satisfy it.
"""

from __future__ import annotations

from typing import Protocol

__all__ = [
    "LayerLRConfig",
    "LayerWDConfig",
    "ModelConfig",
    "OptimizerConfig",
    "SplitTaskConfig",
    "TaskConfig",
    "TrainingConfig",
    "TrainingScheduleConfig",
]


class ModelConfig(Protocol):
    """The ``ModelConfig`` fields ``make_model`` reads."""

    @property
    def n_layers(self) -> int:
        """The ``n_layers`` the source config carries."""
        ...

    @property
    def d_model(self) -> int:
        """The ``d_model`` the source config carries."""
        ...

    @property
    def n_heads(self) -> int:
        """The ``n_heads`` the source config carries."""
        ...

    @property
    def d_head(self) -> int:
        """The ``d_head`` the source config carries."""
        ...

    @property
    def d_mlp(self) -> int:
        """The ``d_mlp`` the source config carries."""
        ...

    @property
    def act_fn(self) -> str:
        """The ``act_fn`` the source config carries."""
        ...

    @property
    def normalization_type(self) -> str:
        """The ``normalization_type`` the source config carries."""
        ...

    @property
    def attn_only(self) -> bool:
        """The ``attn_only`` the source config carries."""
        ...

    @property
    def use_attn_result(self) -> bool:
        """The ``use_attn_result`` the source config carries."""
        ...

    @property
    def use_hook_mlp_in(self) -> bool:
        """The ``use_hook_mlp_in`` the source config carries."""
        ...


class TaskConfig(Protocol):
    """The ``TaskConfig`` fields ``make_model`` reads."""

    @property
    def d_vocab(self) -> int:
        """The ``d_vocab`` the source config carries."""
        ...

    @property
    def d_vocab_out(self) -> int:
        """The ``d_vocab_out`` the source config carries."""
        ...

    @property
    def n_ctx(self) -> int:
        """The ``n_ctx`` the source config carries."""
        ...


class OptimizerConfig(Protocol):
    """The ``OptimizerConfig`` fields ``make_optimizer`` reads."""

    @property
    def lr(self) -> float:
        """The ``lr`` the source config carries."""
        ...

    @property
    def beta1(self) -> float:
        """The ``beta1`` the source config carries."""
        ...

    @property
    def beta2(self) -> float:
        """The ``beta2`` the source config carries."""
        ...

    @property
    def eps(self) -> float:
        """The ``eps`` the source config carries."""
        ...

    @property
    def weight_decay(self) -> float:
        """The ``weight_decay`` the source config carries."""
        ...


class LayerLRConfig(Protocol):
    """Per-layer-group LR scales, read with ``getattr(cfg, group, 1.0)``."""


class LayerWDConfig(Protocol):
    """Per-layer-group weight-decay scales, read with ``getattr(cfg, group, 1.0)``."""


class TrainingScheduleConfig(Protocol):
    """The ``TrainingScheduleConfig`` fields ``make_optimizer`` reads."""

    @property
    def use_per_layer_groups(self) -> bool:
        """The ``use_per_layer_groups`` the source config carries."""
        ...

    @property
    def layer_lr(self) -> LayerLRConfig:
        """The ``layer_lr`` the source config carries."""
        ...

    @property
    def layer_wd(self) -> LayerWDConfig:
        """The ``layer_wd`` the source config carries."""
        ...


class ParityDataset(Protocol):
    """The source's parity dataset; named only; its ``make_dataset`` branch is not carried."""


class SplitTaskConfig(Protocol):
    """The ``TaskConfig`` fields ``make_dataset`` reads on the mod-p addition path."""

    @property
    def operation(self) -> str:
        """The ``operation`` the source config carries."""
        ...

    @property
    def group_size(self) -> int:
        """The ``group_size`` the source config carries."""
        ...

    @property
    def random_labels(self) -> bool:
        """The ``random_labels`` the source config carries."""
        ...

    @property
    def data_seed(self) -> int:
        """The ``data_seed`` the source config carries."""
        ...

    @property
    def n_total(self) -> int:
        """The ``n_total`` the source config carries."""
        ...

    @property
    def n_train(self) -> int:
        """The ``n_train`` the source config carries."""
        ...


class TrainingConfig(Protocol):
    """The ``TrainingConfig`` fields ``setup_determinism`` reads."""

    @property
    def matmul_precision(self) -> str:
        """The ``matmul_precision`` the source config carries."""
        ...

    @property
    def deterministic(self) -> bool:
        """The ``deterministic`` the source config carries."""
        ...
