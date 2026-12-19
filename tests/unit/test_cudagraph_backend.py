from dataclasses import replace

import numpy as np
import pytest
import torch
from torch.testing import assert_close

from cgeval.adapters.backends.cudagraph import CudaGraphBackend, source_columns
from cgeval.adapters.backends.eager import EagerBackend
from cgeval.app.api import NANDA_SPEC
from cgeval.core.arithmetic import Device, Impl, MatmulPrecision
from cgeval.core.errors import UnknownBackendError
from cgeval.core.metrics import MetricName
from cgeval.core.ports import BackendName, MemorySink, Role
from cgeval.core.spec import OptimSpec, RunSpec

_MODEL = NANDA_SPEC.model
_OPTIM = OptimSpec(lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=1.0)
_SPEC = RunSpec(_MODEL, _OPTIM, 0.3, 10, 5, 5)
_SPLIT_SEED = 500
_NOT_RECORDED = MetricName.GRAD_COS_SIM_MEM

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def test_lanes_declare_the_oracle_arithmetic_on_cuda() -> None:
    fp32 = CudaGraphBackend(BackendName.CUDAGRAPH, _SPEC, _SPLIT_SEED).capabilities()
    tf32 = CudaGraphBackend(BackendName.CUDAGRAPH_TF32, _SPEC, _SPLIT_SEED).capabilities()
    assert fp32.arithmetic.impl is Impl.ORACLE_GRAPH_CAPTURE
    assert fp32.arithmetic.device is Device.CUDA
    assert fp32.arithmetic.matmul is MatmulPrecision.FP32
    assert fp32.role is Role.UNDER_TEST
    assert tf32.arithmetic.matmul is MatmulPrecision.TF32
    assert tf32.role is Role.CHARACTERISED


def test_a_non_cudagraph_name_is_refused() -> None:
    with pytest.raises(UnknownBackendError):
        CudaGraphBackend(BackendName.CPU, _SPEC, _SPLIT_SEED)


def test_every_metric_but_one_maps_to_a_source_column() -> None:
    columns = source_columns()
    assert len(columns) == len(MetricName)
    assert [m for m, c in zip(MetricName, columns, strict=True) if c is None] == [_NOT_RECORDED]
    assert len({c for c in columns if c is not None}) == len(MetricName) - 1


@needs_cuda
def test_train_tracks_the_eager_gpu_lane() -> None:
    sink = MemorySink()
    graph = CudaGraphBackend(BackendName.CUDAGRAPH, _SPEC, _SPLIT_SEED).train([0], sink)
    eager = EagerBackend(BackendName.EAGER_GPU, _SPEC, _SPLIT_SEED).train([0], MemorySink())
    assert len(sink.windows) == 2
    assert_close(graph.metrics.steps, eager.metrics.steps)
    keep = [m for m in MetricName if m is not _NOT_RECORDED]
    g, e = graph.metrics.values[:, :, keep], eager.metrics.values[:, :, keep]
    # Absolute limit only (rtol=0). Measured on the 4090 over this run: max |diff| 7.6e-6;
    # atol 1e-4 is about 13x above it.
    np.testing.assert_allclose(g, e, rtol=0.0, atol=1e-4)
    assert np.isnan(graph.metrics.values[:, :, _NOT_RECORDED]).all()


@needs_cuda
def test_steps_without_metrics_train_bit_for_bit_the_same() -> None:
    sparse = CudaGraphBackend(BackendName.CUDAGRAPH, _SPEC, _SPLIT_SEED).train([0], MemorySink())
    every_step = replace(_SPEC, metrics_every_steps=1)
    dense = CudaGraphBackend(BackendName.CUDAGRAPH, every_step, _SPLIT_SEED).train(
        [0], MemorySink()
    )
    for name, param in dense.final_states[0].params.items():
        assert torch.equal(param, sparse.final_states[0].params[name]), name
    np.testing.assert_array_equal(sparse.metrics.values, dense.metrics.values[:, 4::5])


@needs_cuda
def test_async_lane_returns_the_sync_lane_rows() -> None:
    sync = CudaGraphBackend(BackendName.CUDAGRAPH, _SPEC, _SPLIT_SEED).train([0], MemorySink())
    sink = MemorySink()
    lane = CudaGraphBackend(BackendName.CUDAGRAPH_ASYNC, _SPEC, _SPLIT_SEED)
    asynchronous = lane.train([0], sink)
    np.testing.assert_array_equal(sync.metrics.values, asynchronous.metrics.values)
    assert len(sink.windows) == 2


@needs_cuda
def test_step_from_matches_the_eager_step() -> None:
    state = EagerBackend(BackendName.EAGER_GPU, _SPEC, _SPLIT_SEED).train([0], MemorySink())
    start = state.final_states[0]
    graph = CudaGraphBackend(BackendName.CUDAGRAPH, _SPEC, _SPLIT_SEED).step_from(start)
    eager = EagerBackend(BackendName.EAGER_GPU, _SPEC, _SPLIT_SEED).step_from(start)
    # Absolute limits only (rtol=0). Measured on the 4090: loss diff 0.0, parameter diff 1.5e-8,
    # second-moment diff 1.7e-13; each limit sits 7x to 6x above the measurement.
    assert_close(graph.loss, eager.loss, rtol=0.0, atol=1e-7)
    for key, value in eager.params_after.items():
        assert_close(graph.params_after[key], value, rtol=0.0, atol=1e-7)
        assert_close(graph.v_after[key], eager.v_after[key], rtol=0.0, atol=1e-12)


@needs_cuda
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype")
def test_the_metric_window_makes_no_host_synchronisation() -> None:
    """NFR-1: zero host synchronisations while the graph replays and copies its metric rows."""
    backend = CudaGraphBackend(BackendName.CUDAGRAPH, _SPEC, _SPLIT_SEED)
    captured = backend.capture(0)
    torch.cuda.set_sync_debug_mode("error")
    try:
        backend.replay_window(captured)
        with pytest.raises(RuntimeError, match="synchronizing"):
            _ = captured.state.static_flat.sum().item()  # the control: a read-back is caught
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
