"""The smallest CUDA-graph trainer the eval accepts: one train step captured once, replayed.

Copy this file, then replace ``self._inner`` with your own captured step. The three methods are the
whole port; everything else is shared with the references, so a difference the eval finds is a
difference in your step. It is ``minimal_eager_gpu`` with the CUDA-graph trainer inside.

This one needs a CUDA device. ``Role.UNDER_TEST`` is what the shipped CUDA-graph trainer already
declares, so ``capabilities()`` passes it through.
"""

from collections.abc import Sequence
from dataclasses import replace

from cgeval.adapters.backends.cudagraph import CudaGraphBackend
from cgeval.core.ports import (
    BackendName,
    Capabilities,
    MetricSink,
    RunResult,
    StepProbe,
    TrainState,
)
from cgeval.core.spec import RunSpec

__all__ = ["MinimalCudaGraph"]


class MinimalCudaGraph:
    """One captured train step, replayed; swap ``_inner`` for your own capture."""

    def __init__(self, name: BackendName, spec: RunSpec, split_seed: int) -> None:
        """Build the trainer the harness names ``name`` for this run spec and split seed."""
        self.name = name
        self._inner = CudaGraphBackend(BackendName.CUDAGRAPH, spec, split_seed)  # <- your step here

    def capabilities(self) -> Capabilities:
        """The captured step's arithmetic and limits (R2, R9)."""
        return self._inner.capabilities()

    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:
        """Train every seed, streaming windows to ``sink``; the result carries our name (R8)."""
        return replace(self._inner.train(seeds, sink), backend=self.name)

    def step_from(self, state: TrainState) -> StepProbe:
        """Run exactly one step from ``state`` (R3 to R6)."""
        return self._inner.step_from(state)
