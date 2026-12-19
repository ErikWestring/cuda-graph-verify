"""The minimal eager GPU trainer meets the contract on the 4090 (a GPU test, never in CI)."""

import pytest
import torch

from cgeval.core.arithmetic import Device
from cgeval.testing import BackendContract
from examples.minimal_eager_gpu.trainer import MinimalEagerGpu

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU"),
]


class TestMinimalEagerGpu(BackendContract):
    """One pytest test per requirement, run on the GPU."""

    factory = staticmethod(MinimalEagerGpu)
    device = Device.CUDA
