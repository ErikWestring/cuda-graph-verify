"""Async metric windows: the source's zero-CPU writer fed from a no-sync replay loop.

``_AsyncWriter`` is ``_src_async``, code-identical to the reference trainer: pinned host mirrors of
the metric storage, one non-blocking D2H per window, and a worker thread that waits on the copy
event and appends rows to ``scalars.jsonl``. The replay loop here only decides which rows a window
holds, so the training thread never waits on the host until the run's final synchronize.
"""

import importlib
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import torch
from numpy.typing import NDArray

from cgeval.adapters._src_capture import GraphState
from cgeval.adapters.graph_capture import CapturedStep

__all__ = ["replay_async"]


class _Writer(Protocol):
    metrics_host: torch.Tensor

    def flush_window(
        self, rows: tuple[int, int], frames: tuple[int, int], steps: list[int]
    ) -> None: ...

    def close(self) -> None: ...


def _lookup_writer() -> Callable[[GraphState, Path, dict[str, object]], _Writer]:  # gpu-only
    """The source's ``_AsyncWriter``, which keeps its underscore name inside the pinned excerpt."""
    cls: object = importlib.import_module("cgeval.adapters._src_async")._AsyncWriter
    return cast("Callable[[GraphState, Path, dict[str, object]], _Writer]", cls)


def replay_async(  # gpu-only
    captured: CapturedStep, n_steps: int, metrics_every: int, flush_every: int
) -> NDArray[np.float32]:
    """Replay ``n_steps`` with a D2H window every ``flush_every`` steps; return the sampled rows.

    A row is sampled at every ``metrics_every``-th step, in the source's column order.
    """
    st = captured.state
    with tempfile.TemporaryDirectory(prefix="cgeval-async-") as tmp:
        writer = _lookup_writer()(st, Path(tmp), {})
        window_start = 0
        try:  # the writer thread stops before its temporary directory is removed
            for step in range(n_steps):
                if captured.replay(step):
                    st.metrics_storage[step].copy_(st.static_flat)
                if (step + 1) % flush_every == 0 or step + 1 == n_steps:
                    sampled = [
                        s for s in range(window_start, step + 1) if (s + 1) % metrics_every == 0
                    ]
                    writer.flush_window((window_start, step + 1), (0, 0), sampled)
                    window_start = step + 1
            torch.cuda.synchronize()
        finally:
            writer.close()
        host = writer.metrics_host[metrics_every - 1 : n_steps : metrics_every]
        return host.numpy().copy()
