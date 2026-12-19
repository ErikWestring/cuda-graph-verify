"""The smallest GPU trainer the eval accepts: plain eager PyTorch steps, wrapped in one class.

Copy this file, then replace ``self._inner`` with your own train step. The three methods are the
whole port; everything else (the model, the data split, the metric rows) is shared with the
references, so a difference the eval finds is a difference in your step.

This one needs a CUDA device. It runs the shipped eager GPU trainer under its own name and
declares ``Role.UNDER_TEST`` so the eval grades it against the reference trainers instead of
treating it as one.
"""

from collections.abc import Sequence
from dataclasses import replace

from cgeval.adapters.backends.eager import EagerBackend
from cgeval.core.ports import (
    BackendName,
    Capabilities,
    MetricSink,
    Role,
    RunResult,
    StepProbe,
    TrainState,
)
from cgeval.core.spec import RunSpec

__all__ = ["MinimalEagerGpu"]


class MinimalEagerGpu:
    """One eager GPU train step per call; swap ``_inner`` for your own step."""

    def __init__(self, name: BackendName, spec: RunSpec, split_seed: int) -> None:
        """Build the trainer the harness names ``name`` for this run spec and split seed."""
        self.name = name
        self._inner = EagerBackend(BackendName.EAGER_GPU, spec, split_seed)  # <- your step here

    def capabilities(self) -> Capabilities:
        """Same arithmetic as the eager GPU trainer, but a trainer under test (R2)."""
        return replace(self._inner.capabilities(), role=Role.UNDER_TEST)

    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:
        """Train every seed, streaming windows to ``sink``; the result carries our name (R8)."""
        return replace(self._inner.train(seeds, sink), backend=self.name)

    def step_from(self, state: TrainState) -> StepProbe:
        """Run exactly one step from ``state`` (R3 to R6)."""
        return self._inner.step_from(state)
