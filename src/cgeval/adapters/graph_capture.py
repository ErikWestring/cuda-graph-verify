"""CapturedStep and capture_step: build, warm up and capture one seed's step graphs.

``build_state``, ``warmup_and_restore``, ``capture_graph`` and ``capture_train_graph`` are
``_src_capture``, code-identical to the reference trainer. This module only runs them in the
source's order for one seed and validates the config first, so every CUDA-graph lane starts from
the same captured step.
"""

from dataclasses import dataclass

import torch

from cgeval.adapters._src_capture import (
    GraphState,
    build_state,
    capture_graph,
    capture_train_graph,
    validate_config_for_cudagraph,
    warmup_and_restore,
)
from cgeval.adapters.source_config import ExperimentConfig

__all__ = ["CapturedStep", "capture_step"]


@dataclass(frozen=True)
class CapturedStep:
    """A seed's state at step 0 and the graphs that advance it one step.

    ``graph`` trains and measures; ``light`` only trains. Without a ``light`` graph every step
    replays ``graph``.
    """

    state: GraphState
    graph: torch.cuda.CUDAGraph
    light: torch.cuda.CUDAGraph | None = None
    metrics_every: int = 1

    def replay(self, step: int) -> bool:
        """Advance 0-based ``step``; True if it was measured and ``static_flat`` is its row."""
        if self.light is None or (step + 1) % self.metrics_every == 0:
            self.graph.replay()
            return True
        self.light.replay()
        return False


def capture_step(config: ExperimentConfig, seed: int, device: str) -> CapturedStep:
    """Validate ``config``, then build, warm up and capture ``seed``'s step graphs.

    The light graph is left out under a weight-decay spike, whose schedule only the full graph
    updates.
    """
    validate_config_for_cudagraph(config)
    state = build_state(config, seed, device)
    warmup_and_restore(state)
    graph = capture_graph(state)
    every = config.logging.metrics_every
    light = None
    if every > 1 and not state.spike_enabled:
        light = capture_train_graph(state, graph.pool())
    torch.cuda.synchronize()
    return CapturedStep(state, graph, light, every)
