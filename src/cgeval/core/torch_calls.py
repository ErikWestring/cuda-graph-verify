"""Typed entry points for the two torch calls whose own annotations are partly unknown.

``Tensor.backward`` and ``Optimizer.step`` carry ``Unknown`` parameter types in torch's source, so
calling them directly leaks an unknown type into strict checking. These wrappers view the object
through a protocol that states the call as this repo uses it.
"""

from typing import Protocol, cast

from torch import Tensor
from torch.optim import Optimizer

__all__ = ["backward", "optimizer_step"]


class _Backward(Protocol):
    def backward(self) -> None: ...


class _Step(Protocol):
    def step(self) -> None: ...


def backward(loss: Tensor) -> None:
    """Back-propagate ``loss`` into the ``.grad`` of its leaves."""
    cast("_Backward", loss).backward()


def optimizer_step(optimizer: Optimizer) -> None:
    """Apply one update with the gradients already in place."""
    cast("_Step", optimizer).step()
