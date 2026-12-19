"""A worked example trainer: the shipped CUDA-graph trainer on a GPU, the eager one on a CPU.

It shows the wiring a real trainer needs (name, capabilities, a ``RunResult`` with your name)
without reimplementing the trainer: the work is done by the shipped ``CudaGraphBackend`` (capture
one train step, replay it) or, with no GPU, by the shipped CPU ``EagerBackend``, so the contract
kit runs anywhere. Replace ``self._inner`` with your own trainer to make it yours.
"""

import logging
import os
from collections.abc import Sequence
from dataclasses import replace

import torch

from cgeval.adapters.backends.cudagraph import CudaGraphBackend
from cgeval.adapters.backends.eager import EagerBackend
from cgeval.core.ports import (
    BackendName,
    Capabilities,
    MetricSink,
    Role,
    RunResult,
    StepProbe,
    TrainerBackend,
    TrainState,
)
from cgeval.core.spec import RunSpec

__all__ = ["MyCudaGraphTrainer"]


class MyCudaGraphTrainer:
    """The example trainer: it reports its own name and delegates the stepping."""

    def __init__(self, name: BackendName, spec: RunSpec, split_seed: int) -> None:
        """Pick the CUDA-graph trainer when a GPU is there, the eager CPU one otherwise.

        Set ``MY_TRAINER_CPU=1`` to force the CPU path on a machine with a GPU.
        """
        self.name = name
        if not torch.cuda.is_available():
            logging.getLogger(__name__).warning(
                "no CUDA GPU is visible: %s runs the eager CPU trainer", name.value
            )
        self._inner: TrainerBackend = (
            CudaGraphBackend(BackendName.CUDAGRAPH, spec, split_seed)
            if torch.cuda.is_available() and not os.environ.get("MY_TRAINER_CPU")
            else EagerBackend(BackendName.CPU, spec, split_seed)
        )

    def capabilities(self) -> Capabilities:
        """The inner trainer's arithmetic and limits, but a trainer under test (R2)."""
        return replace(self._inner.capabilities(), role=Role.UNDER_TEST)

    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:
        """Train through the inner trainer; the result carries this trainer's name."""
        return replace(self._inner.train(seeds, sink), backend=self.name)

    def step_from(self, state: TrainState) -> StepProbe:
        """One step from ``state`` through the inner trainer."""
        return self._inner.step_from(state)
