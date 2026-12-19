"""GPU canary for ``stale_input_pointer``: a batch loaded after capture that the graph never reads.

Two trainers load the same new batch after capture. One writes it into the captured buffer; the
planted fault rebinds the name instead, so the graph keeps reading the old buffer. The S3
comparator (bitwise) must tell them apart.
"""

import pytest
import torch

from cgeval.adapters.backends.cudagraph import CudaGraphBackend
from cgeval.app.gpu_canary import GPU_SPEC, LoadsAfterCapture, rebind_the_name, write_into_buffer
from cgeval.core.ports import BackendName, BitwisePair, MemorySink, RunResult

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device"),
]


def _run(backend: CudaGraphBackend) -> RunResult:
    return backend.train([0], MemorySink())


def test_a_stale_input_pointer_turns_the_bitwise_comparison_red() -> None:
    correct = _run(LoadsAfterCapture(write_into_buffer))
    stale = _run(LoadsAfterCapture(rebind_the_name))
    untouched = _run(CudaGraphBackend(BackendName.CUDAGRAPH, GPU_SPEC, 500))

    assert BitwisePair.of(correct, stale).compare().max_ulp > 0
    # The fault is what it claims to be: the graph still reads the batch it was captured on.
    assert BitwisePair.of(untouched, stale).compare().max_ulp == 0
