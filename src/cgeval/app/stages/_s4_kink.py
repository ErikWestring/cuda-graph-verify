"""The error a ReLU gate flip can add to one step's gradients (ADR-0002 point 6).

A pre-activation within fp32 noise of zero may be positive in one lane and negative in another.
The flip changes the gradient by that sample's whole upstream gradient, not by an ulp, so no
ulp-sized floor can cover it. This module measures the size of that change in float64: it takes
the gradient once as is and once with every near-zero pre-activation flipped, and the absolute
difference is the extra allowance of each gradient element.
"""

from collections.abc import Callable
from typing import Protocol, cast

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor
from transformer_lens import HookedTransformer

from cgeval.core.numerics.margins import MarginPolicy
from cgeval.core.oracle_model import make_oracle
from cgeval.core.ports import TrainState
from cgeval.core.spec import RunSpec
from cgeval.core.task import make_split

__all__ = ["flip_allowance"]

_PRE = "blocks.{}.mlp.hook_pre"


class _Hookable(Protocol):
    """The one TransformerLens method used here; the library ships no type for it."""

    def run_with_hooks(
        self, tokens: Tensor, *, fwd_hooks: list[tuple[str, Callable[[Tensor, object], Tensor]]]
    ) -> Tensor: ...


class _Forward:
    """The oracle's forward pass; its near-zero pre-activations can be flipped or just measured."""

    def __init__(self, model: HookedTransformer, inputs: Tensor, labels: Tensor) -> None:
        self.model, self.inputs, self.labels = model, inputs, labels

    def _run(self, rows: slice, edit: Callable[[Tensor], Tensor]) -> Tensor:
        def hook(pre: Tensor, hook: object) -> Tensor:
            return edit(pre)

        hooks = [(_PRE.format(i), hook) for i in range(int(self.model.cfg.n_layers))]
        out = cast(_Hookable, self.model).run_with_hooks(self.inputs[rows], fwd_hooks=hooks)
        return out[:, -1, :]

    def min_abs_pre(self) -> Tensor:
        """Per sample, the smallest ``|pre-activation|`` over every layer, position and unit."""
        seen: list[Tensor] = []

        def record(pre: Tensor) -> Tensor:
            seen.append(pre.detach().abs().flatten(1).amin(dim=1))
            return pre

        with torch.no_grad():
            self._run(slice(None), record)
        return torch.stack(seen).amin(dim=0)

    def max_abs_pre(self) -> float:
        """The largest ``|pre-activation|`` of the batch."""
        top: list[float] = []

        def record(pre: Tensor) -> Tensor:
            top.append(float(pre.detach().abs().max()))
            return pre

        with torch.no_grad():
            self._run(slice(None), record)
        return max(top)

    def grads(self, row: int, flip_tau: float | None) -> dict[str, NDArray[np.float64]]:
        """One sample's float64 gradient, its near-zero gates flipped when ``flip_tau``."""

        def edit(pre: Tensor) -> Tensor:
            if flip_tau is None:
                return pre
            near = (pre.abs() < flip_tau).to(pre.dtype)
            return pre + (-2.0 * pre).detach() * near

        names, params = zip(*self.model.named_parameters(), strict=True)
        logits = self._run(slice(row, row + 1), edit)
        loss = F.cross_entropy(logits, self.labels[row : row + 1])
        grads = torch.autograd.grad(loss, params, materialize_grads=True)
        return {n: g.detach().numpy().copy() for n, g in zip(names, grads, strict=True)}


def flip_allowance(
    spec: RunSpec, split_seed: int, state: TrainState, policy: MarginPolicy
) -> dict[str, NDArray[np.float64]]:
    """The gradient change a gate flip can cause, keyed ``grad.<param name>``, per element.

    The sum over the samples with a near-zero gate of that sample's own change, so a lane that
    flips only some of the gates cannot exceed it by cancellation between samples.
    """
    split = make_split(spec.model.p, spec.train_fraction, split_seed)
    model = make_oracle(spec.model, 0).double()
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(state.params[name].double())
    run = _Forward(model, split.train_inputs, split.train_labels)
    tau = policy.arbiter_kink_ulps * float(np.spacing(np.float32(run.max_abs_pre())))
    near_rows = [int(r) for r in torch.nonzero(run.min_abs_pre() < tau).flatten()]
    n = len(split.train_inputs)
    total: dict[str, NDArray[np.float64]] = {
        f"grad.{k}": np.zeros(p.shape, dtype=np.float64) for k, p in model.named_parameters()
    }
    for row in near_rows:
        base, flipped = run.grads(row, None), run.grads(row, tau)
        for k in base:
            total[f"grad.{k}"] += np.abs(flipped[k] - base[k]) / n
    return total
