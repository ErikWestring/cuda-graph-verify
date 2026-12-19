"""Structural types for the source's phase FSM config and the vectorized trainer state.

Split from ``source_types`` to keep each module small. The ``_src_fsm`` and ``_src_vectorized``
excerpts import these Protocols under the source's names for the type checker only; the
annotations are never evaluated at runtime (``from __future__ import annotations``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from torch import Tensor

    from cgeval.core._src_vectorized import BatchedFSM

__all__ = ["TransitionConfig", "VecState"]


class TransitionConfig(Protocol):
    """The ``TransitionConfig`` fields ``GraphPhaseFSM`` and ``BatchedFSM`` read."""

    @property
    def memorizing_train_acc(self) -> float:
        """The ``memorizing_train_acc`` the source config carries."""
        ...

    @property
    def memorized_sustain_steps(self) -> int:
        """The ``memorized_sustain_steps`` the source config carries."""
        ...

    @property
    def memorized_train_loss(self) -> float:
        """The ``memorized_train_loss`` the source config carries."""
        ...

    @property
    def memorized_grad_cos_sustain(self) -> int:
        """The ``memorized_grad_cos_sustain`` the source config carries."""
        ...

    @property
    def grokking_onset_test_acc(self) -> float:
        """The ``grokking_onset_test_acc`` the source config carries."""
        ...

    @property
    def grokked_test_acc(self) -> float:
        """The ``grokked_test_acc`` the source config carries."""
        ...

    @property
    def grokked_sustain_steps(self) -> int:
        """The ``grokked_sustain_steps`` the source config carries."""
        ...


class VecState(Protocol):
    """The ``VecState`` fields ``_adamw_step`` and the metric recorders read and update in place."""

    @property
    def params(self) -> dict[str, Tensor]:
        """The ``params`` the source config carries."""
        ...

    @property
    def m(self) -> dict[str, Tensor]:
        """The ``m`` the source config carries."""
        ...

    @property
    def v(self) -> dict[str, Tensor]:
        """The ``v`` the source config carries."""
        ...

    @property
    def step_t(self) -> Tensor:
        """The ``step_t`` the source config carries."""
        ...

    @property
    def beta1(self) -> Tensor:
        """The ``beta1`` the source config carries."""
        ...

    @property
    def beta2(self) -> Tensor:
        """The ``beta2`` the source config carries."""
        ...

    @property
    def eps(self) -> Tensor:
        """The ``eps`` the source config carries."""
        ...

    @property
    def lr(self) -> Tensor:
        """The ``lr`` the source config carries."""
        ...

    @property
    def wd_base(self) -> Tensor:
        """The ``wd_base`` the source config carries."""
        ...

    @property
    def fsm(self) -> BatchedFSM:
        """The ``fsm`` the source config carries."""
        ...

    @property
    def mem_grad(self) -> dict[str, Tensor]:
        """The ``mem_grad`` the source config carries."""
        ...

    @property
    def static_row(self) -> Tensor:
        """The ``static_row`` the source config carries."""
        ...

    @property
    def n_seeds(self) -> int:
        """The ``n_seeds`` the source config carries."""
        ...
