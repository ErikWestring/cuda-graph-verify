"""FASTMATH: new names around the source's vectorized arithmetic, which is copied, never rewritten.

The forward (``fwd_last_pos`` / ``fwd_multilayer``), the ``vmap(grad)`` and eval builders and the
in-place AdamW step are ``_src_vectorized``, code-identical to the reference trainer's
``vectorized.py``. This module picks the forward for the model depth and holds the state the AdamW
step mutates. Parameter names are TransformerLens's (``blocks.0.attn.W_Q``), as in the source; every
tensor carries a leading seed dimension wherever a function says ``stacked``.
"""

from dataclasses import dataclass
from typing import NamedTuple, Self

import torch
from torch import Tensor

from cgeval.core._src_vectorized import FIELD_NAMES
from cgeval.core.errors import SpecError
from cgeval.core.phase_fsm import BatchedFSM, Transitions
from cgeval.core.source_api import (
    Forward,
    Params,
    adamw_step,
    batched_eval_fn,
    batched_grad_fn,
    select_forward,
)
from cgeval.core.spec import OptimSpec

__all__ = [
    "GradResult",
    "Params",
    "VecAdamW",
    "batched_eval",
    "batched_grad",
    "forward_last",
    "n_layers_of",
]


_LAYER_KEY = "blocks.{}.attn.W_Q"


def n_layers_of(params: Params) -> int:
    """Return the depth of a TransformerLens parameter dict; raise ``SpecError`` if it has none."""
    depth = 0
    while _LAYER_KEY.format(depth) in params:
        depth += 1
    if depth == 0:
        raise SpecError(f"no {_LAYER_KEY.format(0)!r} in params: {sorted(params)[:4]}")
    return depth


def _forward(params: Params) -> Forward:
    forward: Forward = select_forward(n_layers_of(params))
    return forward


def forward_last(params: Params, tokens: Tensor) -> Tensor:
    """Return the logits ``(batch, p)`` at the last position, for one seed's unstacked params."""
    return _forward(params)(params, tokens)


class GradResult(NamedTuple):
    """Per-seed gradients (stacked like the params) and the loss and accuracy ``(n_seeds,)``."""

    grads: Params
    loss: Tensor
    acc: Tensor


def batched_grad(stacked: Params, tokens: Tensor, labels: Tensor) -> GradResult:
    """Return every seed's loss gradient at once; the batch is shared across seeds."""
    grads, (loss, acc) = batched_grad_fn(_forward(stacked))(stacked, tokens, labels)
    return GradResult(grads, loss, acc)


def batched_eval(stacked: Params, tokens: Tensor, labels: Tensor) -> tuple[Tensor, Tensor]:
    """Return every seed's loss and accuracy ``(n_seeds,)`` on a shared batch."""
    loss, acc = batched_eval_fn(_forward(stacked))(stacked, tokens, labels)
    return loss, acc


@dataclass
class VecAdamW:
    """The ``VecState`` fields the source's AdamW step and metric recorders read and mutate.

    Hyper-parameters are 0-d device tensors, as in the source, so a captured graph reads their
    current values instead of freezing capture-time Python floats. ``fsm`` is the source's
    ``BatchedFSM``; with no weight-decay boost its ``wd_mult`` stays 1 for every seed.
    ``static_row`` ``(n_seeds, len(FIELD_NAMES))`` is the metric row the graph fills in place;
    ``mem_grad`` holds each seed's gradient latched at MEMORIZED onset.
    """

    params: Params
    m: Params
    v: Params
    step_t: Tensor
    beta1: Tensor
    beta2: Tensor
    eps: Tensor
    lr: Tensor
    wd_base: Tensor
    fsm: BatchedFSM
    mem_grad: Params
    static_row: Tensor
    n_seeds: int

    @classmethod
    def create(cls, stacked: Params, optim: OptimSpec) -> Self:
        """Wrap ``stacked`` (updated in place) with zero moments, step 0 and an unboosted FSM."""
        first = next(iter(stacked.values()))
        n_seeds = first.shape[0]

        def scalar(value: float) -> Tensor:
            return torch.tensor(value, dtype=torch.float32, device=first.device)

        return cls(
            params=stacked,
            m={k: torch.zeros_like(p) for k, p in stacked.items()},
            v={k: torch.zeros_like(p) for k, p in stacked.items()},
            step_t=scalar(0.0),
            beta1=scalar(optim.beta1),
            beta2=scalar(optim.beta2),
            eps=scalar(optim.eps),
            lr=scalar(optim.lr),
            wd_base=scalar(optim.weight_decay),
            fsm=BatchedFSM(Transitions(), n_seeds=n_seeds, device=str(first.device)),
            mem_grad={k: torch.zeros_like(p) for k, p in stacked.items()},
            static_row=torch.zeros(n_seeds, len(FIELD_NAMES), device=first.device),
            n_seeds=n_seeds,
        )

    def step(self, grads: Params) -> None:
        """Apply one AdamW step to every seed with the source's ``_adamw_step``."""
        adamw_step(self, grads)
