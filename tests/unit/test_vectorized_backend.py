import numpy as np
import pytest
import torch
from torch.testing import assert_close

from cgeval.adapters.backends.eager import EagerBackend
from cgeval.adapters.backends.vectorized import VectorizedBackend
from cgeval.app.api import NANDA_SPEC
from cgeval.core.arithmetic import Device, Impl
from cgeval.core.errors import UnknownBackendError
from cgeval.core.metrics import MetricName
from cgeval.core.ports import BackendName, MemorySink, Role
from cgeval.core.spec import OptimSpec, RunSpec

_MODEL = NANDA_SPEC.model
_OPTIM = OptimSpec(lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=1.0)
_SPEC = RunSpec(_MODEL, _OPTIM, 0.3, 10, 5, 5)
_SPLIT_SEED = 500

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def test_declares_the_fastmath_arithmetic_on_cuda() -> None:
    caps = VectorizedBackend(BackendName.VECTORIZED, _SPEC, _SPLIT_SEED).capabilities()
    assert caps.arithmetic.impl is Impl.FASTMATH
    assert caps.arithmetic.device is Device.CUDA
    assert caps.role is Role.UNDER_TEST


def test_a_non_vectorized_name_is_refused() -> None:
    with pytest.raises(UnknownBackendError):
        VectorizedBackend(BackendName.CUDAGRAPH, _SPEC, _SPLIT_SEED)


def test_flush_streams_every_row_once_in_flush_sized_windows() -> None:
    backend = VectorizedBackend(BackendName.VECTORIZED, _SPEC, _SPLIT_SEED)
    steps = np.arange(5, 25, 5, dtype=np.int64)
    values = np.arange(2 * len(steps) * len(MetricName), dtype=np.float32).reshape(
        2, len(steps), len(MetricName)
    )
    sink = MemorySink()
    backend._flush(sink, (0, 1), steps, values)
    per_flush = _SPEC.flush_every_steps // _SPEC.metrics_every_steps
    assert all(len(w.steps) <= per_flush for w in sink.windows)
    assert np.concatenate([w.steps for w in sink.windows]).tolist() == steps.tolist()
    assert np.array_equal(np.concatenate([w.values for w in sink.windows], axis=1), values)


@needs_cuda
def test_train_streams_windows_at_the_cadence() -> None:
    sink = MemorySink()
    run = VectorizedBackend(BackendName.VECTORIZED, _SPEC, _SPLIT_SEED).train([0, 1], sink)
    assert run.metrics.values.shape == (2, 2, len(MetricName))
    assert run.metrics.steps.tolist() == [5, 10]
    assert len(sink.windows) == 2
    assert not np.isnan(run.metrics.values).any()


@needs_cuda
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype")
def test_the_metric_window_makes_no_host_synchronisation() -> None:
    """NFR-1: zero host synchronisations while the graphs replay and copy their metric rows."""
    backend = VectorizedBackend(BackendName.VECTORIZED, _SPEC, _SPLIT_SEED)
    graphs = backend.capture([0, 1])
    torch.cuda.set_sync_debug_mode("error")
    try:
        assert backend.replay_window(graphs) == 2
        with pytest.raises(RuntimeError, match="synchronizing"):
            _ = graphs.state.static_row.sum().item()  # the control: a read-back is caught
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()


@needs_cuda
def test_each_seed_trains_as_if_alone() -> None:
    backend = VectorizedBackend(BackendName.VECTORIZED, _SPEC, _SPLIT_SEED)
    both = backend.train([0, 1], MemorySink())
    alone = backend.train([1], MemorySink())
    # Absolute limit only (rtol=0). Measured on the 4090: max |diff| 1.9e-6 over all metrics;
    # atol 2e-5 is about 10x above it.
    np.testing.assert_allclose(both.metrics.values[1], alone.metrics.values[0], rtol=0.0, atol=2e-5)


@needs_cuda
def test_train_tracks_the_eager_gpu_lane() -> None:
    vec = VectorizedBackend(BackendName.VECTORIZED, _SPEC, _SPLIT_SEED).train([0], MemorySink())
    eager = EagerBackend(BackendName.EAGER_GPU, _SPEC, _SPLIT_SEED).train([0], MemorySink())
    assert_close(vec.metrics.steps, eager.metrics.steps)
    keep = [MetricName.TRAIN_LOSS, MetricName.TEST_LOSS, MetricName.TOTAL_PARAM_NORM]
    # Measured on the 4090 over this 10-step run: max |diff| 0.0 (the lanes agree bit for bit
    # here); atol 1e-5 is a float32 floor, not a fitted margin.
    np.testing.assert_allclose(
        vec.metrics.values[:, :, keep], eager.metrics.values[:, :, keep], rtol=0.0, atol=1e-5
    )


@needs_cuda
def test_step_from_tracks_the_eager_step() -> None:
    start = EagerBackend(BackendName.EAGER_GPU, _SPEC, _SPLIT_SEED).train([0], MemorySink())
    state = start.final_states[0]
    vec = VectorizedBackend(BackendName.VECTORIZED, _SPEC, _SPLIT_SEED).step_from(state)
    eager = EagerBackend(BackendName.EAGER_GPU, _SPEC, _SPLIT_SEED).step_from(state)
    # Absolute limit only (rtol=0). Measured on the 4090: loss diff 0.0, parameter diff 7.3e-8
    # (the AdamW update); atol 1e-6 is about 14x above the largest.
    assert_close(vec.loss, eager.loss, rtol=0.0, atol=1e-6)
    for key, value in eager.params_after.items():
        assert_close(vec.params_after[key], value, rtol=0.0, atol=1e-6)
