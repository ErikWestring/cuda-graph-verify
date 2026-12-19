"""The two GPU canaries of the kill matrix, planted into the real CUDA-graph trainers.

``single_async_buffer``: every metric window is copied into one window-sized host buffer, so a
later window overwrites the earlier one. ``stale_input_pointer``: a batch loaded after capture is
bound to a new name instead of written into the captured buffer, so the graph keeps reading the old
one. Each is killed when the S3 comparator (bitwise) is red on the faulty trainer while the
matching clean pair is bit-identical. Needs a CUDA device.
"""

import importlib
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast
from unittest.mock import patch

import torch

from cgeval.adapters import async_io
from cgeval.adapters._src_capture import (
    GraphState,
    build_state,
    capture_graph,
    validate_config_for_cudagraph,
    warmup_and_restore,
)
from cgeval.adapters.backends.cudagraph import CudaGraphBackend
from cgeval.adapters.graph_capture import CapturedStep
from cgeval.adapters.sync_guard import ForbidHostSync
from cgeval.app.api import NANDA_SPEC
from cgeval.core.errors import HostSyncError
from cgeval.core.ports import BackendName, BitwisePair, MemorySink, RunResult
from cgeval.core.spec import RunSpec

__all__ = [
    "GPU_SPEC",
    "LoadsAfterCapture",
    "OneBufferWriter",
    "kill_async_buffer",
    "kill_stale_pointer",
]

# 10 steps, flushed every 5: two windows, so there is something to overwrite.
GPU_SPEC = RunSpec(NANDA_SPEC.model, NANDA_SPEC.optim, 0.3, 10, 5, 5)
_CAPTURE_STEPS = 500
_DEVICE = "cuda"


class _InnerWriter(Protocol):
    metrics_host: torch.Tensor

    def close(self) -> None: ...


class OneBufferWriter:
    """The planted writer: each window lands at the start of the host mirror.

    It wraps the source's writer (which keeps its underscore name inside the pinned excerpt) and
    replaces only ``flush_window``.
    """

    def __init__(self, st: GraphState, out_dir: Path, cfg: dict[str, object]) -> None:
        """Wrap a real writer for ``st`` and share its host mirror."""
        cls: object = importlib.import_module("cgeval.adapters._src_async")._AsyncWriter
        self._inner = cast("Callable[[GraphState, Path, dict[str, object]], _InnerWriter]", cls)(
            st, out_dir, cfg
        )
        self._st = st
        self.metrics_host = self._inner.metrics_host

    def flush_window(
        self, rows: tuple[int, int], frames: tuple[int, int], steps: list[int]
    ) -> None:
        """Overwrite the one buffer instead of filling this window's rows."""
        first, end = rows
        if first == 0:
            self.metrics_host.zero_()  # unfilled rows read as zeros, not as leftover memory
        self.metrics_host[: end - first].copy_(self._st.metrics_storage[first:end])

    def close(self) -> None:
        """Close the wrapped writer."""
        self._inner.close()


def write_into_buffer(st: GraphState) -> None:
    """The correct load: the new batch goes into the buffer the graph reads."""
    st.train_in.copy_(st.train_in.roll(1, 0))


def rebind_the_name(st: GraphState) -> None:
    """The planted load: the name moves to the new batch, the graph keeps the old one."""
    st.train_in = st.train_in.roll(1, 0)


class LoadsAfterCapture(CudaGraphBackend):
    """A CUDA-graph trainer that loads a new batch right after capture, as ``load`` says."""

    def __init__(self, load: Callable[[GraphState], None]) -> None:
        """``load`` runs on the captured state once, right after capture."""
        super().__init__(BackendName.CUDAGRAPH, GPU_SPEC, _CAPTURE_STEPS)
        self._load = load

    def capture(self, seed: int) -> CapturedStep:
        """Capture, then load the new batch the way ``load`` does."""
        captured = super().capture(seed)
        self._load(captured.state)
        return captured


class ScheduledLrBackend(CudaGraphBackend):
    """A CUDA-graph trainer that follows a linearly decaying lr schedule.

    ``lr_in_graph`` True keeps the lr in a device tensor the graph reads and rewrites it each step.
    False is the planted fault: the host sets a new python lr each step, but the graph was captured
    with the first one and never reads it again.
    """

    def __init__(self, lr_in_graph: bool) -> None:
        """Bind the lane and choose where the lr lives."""
        super().__init__(BackendName.CUDAGRAPH, GPU_SPEC, _CAPTURE_STEPS)
        self._lr_in_graph = lr_in_graph
        self._lr_tensor = torch.empty(0)

    def capture(self, seed: int) -> CapturedStep:
        """The source's capture order, with the lr turned into a tensor first when asked."""
        validate_config_for_cudagraph(self._config(self._spec.n_steps))
        state = build_state(self._config(self._spec.n_steps), seed, _DEVICE)
        warmup_and_restore(state)
        group = state.optimizer.param_groups[0]
        if self._lr_in_graph:
            self._lr_tensor = torch.tensor(float(group["lr"]), device=_DEVICE)
            group["lr"] = self._lr_tensor
        graph = capture_graph(state)
        torch.cuda.synchronize()
        return CapturedStep(state, graph)

    def replay_window(self, captured: CapturedStep) -> None:
        """Replay each step at its scheduled lr."""
        group = captured.state.optimizer.param_groups[0]
        n_steps = self._spec.n_steps
        base_lr = self._spec.optim.lr
        for step in range(n_steps):
            lr = base_lr * (1.0 - step / (2 * n_steps))
            if self._lr_in_graph:
                self._lr_tensor.fill_(lr)
            else:
                group["lr"] = lr
            captured.graph.replay()
            captured.state.metrics_storage[step].copy_(captured.state.static_flat)


class SyncInWindowBackend(CudaGraphBackend):
    """A CUDA-graph trainer that reads one metric back to the host every step."""

    def __init__(self) -> None:
        """Bind the synchronous CUDA-graph lane."""
        super().__init__(BackendName.CUDAGRAPH, GPU_SPEC, _CAPTURE_STEPS)

    def replay_window(self, captured: CapturedStep) -> None:
        """The planted fault: an ``.item()`` inside the window."""
        st = captured.state
        with ForbidHostSync():
            for step in range(self._spec.n_steps):
                captured.graph.replay()
                st.metrics_storage[step].copy_(st.static_flat)
                _ = st.static_flat[0].item()


def _run(name: BackendName) -> RunResult:
    return CudaGraphBackend(name, GPU_SPEC, _CAPTURE_STEPS).train([0], MemorySink())


def _ulp(a: RunResult, b: RunResult) -> int:
    return BitwisePair.of(a, b).compare().max_ulp


def kill_async_buffer() -> tuple[bool, str]:
    """(killed, detail): the bitwise comparison is red only with the planted writer."""
    synchronous = _run(BackendName.CUDAGRAPH)
    clean_ulp = _ulp(synchronous, _run(BackendName.CUDAGRAPH_ASYNC))
    with patch.object(async_io, "_lookup_writer", lambda: OneBufferWriter):
        faulty_ulp = _ulp(synchronous, _run(BackendName.CUDAGRAPH_ASYNC))
    killed = clean_ulp == 0 and faulty_ulp > 0
    return killed, f"S3 bitwise vs synchronous: clean {clean_ulp} ulp, planted {faulty_ulp} ulp"


def kill_constant_lr() -> tuple[bool, str]:
    """(killed, detail): a scheduled lr the graph never reads differs bitwise from one it reads."""
    scheduled = ScheduledLrBackend(lr_in_graph=True).train([0], MemorySink())
    captured_constant = ScheduledLrBackend(lr_in_graph=False).train([0], MemorySink())
    unscheduled = _run(BackendName.CUDAGRAPH)
    schedule_ulp, control_ulp = (
        _ulp(scheduled, captured_constant),
        _ulp(unscheduled, captured_constant),
    )
    killed = schedule_ulp > 0 and control_ulp == 0
    detail = (
        f"S3 bitwise: scheduled vs captured-constant {schedule_ulp} ulp, "
        f"constant-lr run vs captured-constant {control_ulp} ulp"
    )
    return killed, detail


def kill_item_in_window() -> tuple[bool, str]:
    """(killed, detail): the clean window runs under the sync guard, the planted one raises."""
    _run(BackendName.CUDAGRAPH)  # the clean window runs with no host sync
    try:
        SyncInWindowBackend().train([0], MemorySink())
    except HostSyncError as exc:
        return True, f"clean window passes, planted .item() raises HostSyncError: {str(exc)[:60]}"
    return False, "the planted .item() in the metric window went unnoticed"


def kill_stale_pointer() -> tuple[bool, str]:
    """(killed, detail): the bitwise comparison tells a stale pointer from a correct load."""
    correct = LoadsAfterCapture(write_into_buffer).train([0], MemorySink())
    stale = LoadsAfterCapture(rebind_the_name).train([0], MemorySink())
    untouched = _run(BackendName.CUDAGRAPH)
    stale_ulp, control_ulp = _ulp(correct, stale), _ulp(untouched, stale)
    killed = stale_ulp > 0 and control_ulp == 0
    detail = f"S3 bitwise: correct vs stale {stale_ulp} ulp, untouched vs stale {control_ulp} ulp"
    return killed, detail
