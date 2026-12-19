"""Typed public names for the source's private helpers in the pinned ``_src_*`` excerpt modules.

The excerpts keep the source's underscore names unchanged and may not carry new code, so the
public handles live here. Each is looked up by name once at import and given the signature the
source documents.
"""

import importlib
from collections.abc import Callable
from typing import cast

from torch import Tensor

from cgeval.core.source_vec_types import VecState

__all__ = [
    "POWER_THRESHOLD",
    "Forward",
    "Params",
    "adamw_step",
    "batched_eval_fn",
    "batched_grad_fn",
    "record_grad_metrics",
    "record_weight_metrics",
    "select_forward",
]

type Params = dict[str, Tensor]
type Forward = Callable[[Params, Tensor], Tensor]


def _lookup(module: str, name: str) -> object:
    value: object = getattr(importlib.import_module(module), name)
    return value


_VECTORIZED = "cgeval.core._src_vectorized"

adamw_step = cast(
    "Callable[[VecState, Params], None]",
    _lookup(_VECTORIZED, "_adamw_step"),
)
batched_grad_fn = cast(
    "Callable[[Forward], Callable[[Params, Tensor, Tensor], tuple[Params, tuple[Tensor, Tensor]]]]",
    _lookup(_VECTORIZED, "_batched_grad_fn"),
)
batched_eval_fn = cast(
    "Callable[[Forward], Callable[[Params, Tensor, Tensor], tuple[Tensor, Tensor]]]",
    _lookup(_VECTORIZED, "_batched_eval_fn"),
)
select_forward = cast(
    "Callable[[int], Forward]",
    _lookup(_VECTORIZED, "_select_forward"),
)
record_grad_metrics = cast(
    "Callable[[VecState, Params], None]",
    _lookup(_VECTORIZED, "_record_grad_metrics"),
)
record_weight_metrics = cast(
    "Callable[[VecState], None]",
    _lookup(_VECTORIZED, "_record_weight_metrics"),
)
POWER_THRESHOLD = cast(
    "float",
    _lookup("cgeval.core._src_neuron_spectrum", "_POWER_THRESHOLD"),
)
