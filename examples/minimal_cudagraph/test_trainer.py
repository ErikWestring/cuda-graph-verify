"""The minimal CUDA-graph trainer meets the contract on the 4090 (a GPU test, never in CI)."""

import pytest
import torch

from cgeval.core.arithmetic import Device
from cgeval.testing import BackendContract
from examples.minimal_cudagraph.trainer import MinimalCudaGraph

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU"),
]


class TestMinimalCudaGraph(BackendContract):
    """One pytest test per requirement, run on the GPU."""

    factory = staticmethod(MinimalCudaGraph)
    device = Device.CUDA
