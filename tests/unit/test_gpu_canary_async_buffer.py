"""GPU canary for ``single_async_buffer``: every metric window copied into one window-sized buffer.

The planted writer copies each window to the start of the host mirror, so a later window overwrites
the earlier one and the later rows are never filled. The S3 comparator (bitwise) between the
synchronous and the asynchronous CUDA-graph trainer must go red.
"""

import pytest
import torch

from cgeval.adapters import async_io
from cgeval.adapters.backends.cudagraph import CudaGraphBackend
from cgeval.app.gpu_canary import GPU_SPEC, OneBufferWriter
from cgeval.core.ports import BackendName, BitwisePair, MemorySink, RunResult

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device"),
]


def _run(name: BackendName) -> RunResult:
    return CudaGraphBackend(name, GPU_SPEC, 500).train([0], MemorySink())


def test_one_shared_async_buffer_turns_the_bitwise_comparison_red(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    synchronous = _run(BackendName.CUDAGRAPH)
    clean = _run(BackendName.CUDAGRAPH_ASYNC)
    monkeypatch.setattr(async_io, "_lookup_writer", lambda: OneBufferWriter)
    faulty = _run(BackendName.CUDAGRAPH_ASYNC)

    assert BitwisePair.of(synchronous, clean).compare().max_ulp == 0
    assert BitwisePair.of(synchronous, faulty).compare().max_ulp > 0
