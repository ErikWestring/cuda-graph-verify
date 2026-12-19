"""Template for a new trainer: copy this file, rename the class, fill in the three methods.

Check it with ``cgeval check-backend my_module:MyBackend`` until every requirement says PASS.
"""

from collections.abc import Sequence

from cgeval.core.ports import (
    BackendName,
    Capabilities,
    MetricSink,
    RunResult,
    StepProbe,
    TrainState,
)
from cgeval.core.spec import RunSpec

__all__ = ["MyBackend"]


class MyBackend:
    """A ``TrainerBackend``: built once from (name, spec, split_seed), then asked to train."""

    def __init__(self, name: BackendName, spec: RunSpec, split_seed: int) -> None:
        """Keep the spec and the split seed; ``name`` is the trainer name the harness gives (R1)."""
        self.name = name
        self._spec = spec
        self._split_seed = split_seed

    def capabilities(self) -> Capabilities:
        """Declare what you are (R2, R9).

        ``arithmetic``: an ``ArithmeticKey(impl, device, matmul)`` naming your arithmetic.
        ``role``: ``Role.UNDER_TEST`` for a trainer you want certified.
        ``n_seeds_max``: >= 1. ``host_sync_every_k``: None (sync every step) or >= 1.
        """
        raise NotImplementedError("fill in capabilities() in your trainer")

    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:
        """Train every seed for ``spec.n_steps`` (R7, R8).

        Stream ``MetricWindow(seeds, steps, values, ...)`` to ``sink``; return a ``RunResult``
        whose ``backend`` is ``self.name``, ``seeds`` the requested seeds, ``key`` your
        ``capabilities().arithmetic`` and ``spec_digest`` ``spec.digest()``.
        """
        raise NotImplementedError("fill in train() in your trainer")

    def step_from(self, state: TrainState) -> StepProbe:
        """Run exactly one step from ``state`` and return it (R3, R4, R5, R6).

        ``state.params`` holds the oracle model's parameters by name; ``adam_m`` and ``adam_v`` hold
        one moment tensor per parameter. Return ``StepProbe`` with the loss, logits, gradients and
        the parameters and moments after the step, all as CPU tensors with the same keys and shapes.
        The same state must give bitwise equal results every time.
        """
        raise NotImplementedError("fill in step_from() in your trainer")
