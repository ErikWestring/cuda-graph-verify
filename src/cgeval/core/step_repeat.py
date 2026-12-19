"""Does one step, run twice from the same state, give the same bits?"""

from collections.abc import Mapping

import torch
from torch import Tensor

from cgeval.core.ports import StepProbe

__all__ = ["first_difference", "named_tensors", "snapshot"]


def named_tensors(probe: StepProbe) -> dict[str, Tensor]:
    """Every tensor of a probe under one flat name."""
    named = {"loss": probe.loss.reshape(1), "logits": probe.logits}
    named.update({f"grad.{k}": v for k, v in probe.grads.items()})
    named.update({f"param.{k}": v for k, v in probe.params_after.items()})
    named.update({f"adam_m.{k}": v for k, v in probe.m_after.items()})
    named.update({f"adam_v.{k}": v for k, v in probe.v_after.items()})
    return named


def snapshot(probe: StepProbe) -> dict[str, Tensor]:
    """A copy of the probe: a trainer that reuses its output buffers would overwrite the first."""
    return {name: t.detach().clone() for name, t in named_tensors(probe).items()}


def first_difference(first: Mapping[str, Tensor], second: StepProbe) -> str | None:
    """The first tensor of ``second`` that is not bitwise equal to ``first``, or None."""
    again = named_tensors(second)
    for name in sorted(set(first) | set(again)):
        if name not in first or name not in again or not torch.equal(first[name], again[name]):
            return name
    return None
