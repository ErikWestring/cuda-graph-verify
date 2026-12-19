"""VecGraphs: the full and light graphs of the vectorized step and their static buffers.

``build_vec_state`` and ``capture_graphs`` are ``adapters/_src_vec_capture``, code-identical to the
reference trainer. This module runs them in the source's order and owns the two-graph cadence: the
full graph (step, eval, every metric) replays on the steps whose row is kept, the light graph (step
only) on the rest. A step is labelled by the count of steps taken after it, as the other backends
label theirs, so the rows are ``every, 2*every, ...``.
"""

from dataclasses import dataclass

import torch

from cgeval.adapters._src_vec_capture import VecState, build_vec_state, capture_graphs
from cgeval.adapters.source_config import ExperimentConfig

__all__ = ["VecGraphs", "capture_vec_graphs"]


@dataclass(frozen=True)
class VecGraphs:
    """N seeds at step 0 and the two graphs that advance them one step."""

    state: VecState
    full: torch.cuda.CUDAGraph
    light: torch.cuda.CUDAGraph | None
    every: int

    def replay(self, step: int) -> bool:
        """Replay the graph for 0-based ``step``; True if it was the full graph (a row is kept)."""
        if self.light is None or (step + 1) % self.every == 0:
            self.full.replay()
            return True
        self.light.replay()
        return False


def capture_vec_graphs(config: ExperimentConfig, seeds: list[int], device: str) -> VecGraphs:
    """Build the batched state for ``seeds`` and capture its full and light graphs."""
    state = build_vec_state(config, len(seeds), device, seeds)
    full, light = capture_graphs(state, config)
    torch.cuda.synchronize()
    return VecGraphs(state, full, light, config.logging.metrics_every)
