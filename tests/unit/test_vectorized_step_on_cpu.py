"""The vmapped FASTMATH step of ``VectorizedBackend.step_from``, run on the CPU.

CPU-only CI has no CUDA graph lane, so without this test it never executes the fast arithmetic the
speedups depend on. The step is the backend's own ``step_from``; the test only moves it
to the CPU: it points the backend's device at ``cpu`` and makes the two pinned host buffers that
the verbatim ``build_vec_state`` allocates ordinary ones, since pinning needs a CUDA driver.
"""

from collections.abc import Callable

import pytest
import torch
from torch.testing import assert_close

from cgeval.adapters.backends import vectorized
from cgeval.adapters.backends.eager import EagerBackend
from cgeval.adapters.backends.vectorized import VectorizedBackend
from cgeval.core.ports import BackendName, MemorySink
from cgeval.core.spec import OptimSpec, RunSpec
from tiny_model import TINY_MODEL

_MODEL = TINY_MODEL
_OPTIM = OptimSpec(lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=1.0)
_SPEC = RunSpec(_MODEL, _OPTIM, 0.3, 20, 5, 10)
_SPLIT_SEED = 500


def _unpinned(zeros: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    def _zeros(*size: int, pin_memory: bool = False, **kwargs: object) -> torch.Tensor:
        del pin_memory
        return zeros(*size, **kwargs)

    return _zeros


def test_the_vmapped_fastmath_step_runs_on_cpu_and_tracks_the_eager_cpu_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cpu = EagerBackend(BackendName.CPU, _SPEC, _SPLIT_SEED)
    state = cpu.train([0], MemorySink()).final_states[0]
    eager = cpu.step_from(state)
    with monkeypatch.context() as patch:
        patch.setattr(vectorized, "_DEVICE", "cpu")
        patch.setattr(torch, "zeros", _unpinned(torch.zeros))
        vec = VectorizedBackend(BackendName.VECTORIZED, _SPEC, _SPLIT_SEED).step_from(state)
    assert vec.params_after.keys() == eager.params_after.keys()
    assert all(p.device.type == "cpu" for p in vec.params_after.values())
    # Absolute limit only (rtol=0). Measured: loss 2.4e-7, gradient 1.0e-8 (max |grad| 0.015),
    # parameters 1.1e-6 (the AdamW update); atol 1e-5 sits about 9x above the largest.
    assert_close(vec.loss, eager.loss, rtol=0.0, atol=1e-5)
    for key, value in eager.grads.items():
        assert_close(vec.grads[key], value, rtol=0.0, atol=1e-5)
    for key, value in eager.params_after.items():
        assert_close(vec.params_after[key], value, rtol=0.0, atol=1e-5)
