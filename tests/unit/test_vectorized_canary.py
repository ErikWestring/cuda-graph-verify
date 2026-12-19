"""The canary vectorized trainer: ``fault=None`` is the normal trainer, and each fault is killed.

``VectorizedCanaryBackend`` copies ``VectorizedBackend``; with nothing planted the two must agree
bit for bit in metrics and final states. Each planted fault is then killed by its own graded check
(``app/vec_canary.py``). Needs a CUDA device.
"""

import pytest
import torch

from cgeval.adapters.backends.vectorized import VectorizedBackend
from cgeval.app.gpu_canary import GPU_SPEC
from cgeval.app.vec_canary import KILLERS
from cgeval.app.vec_canary_backend import VectorizedCanaryBackend
from cgeval.app.vec_canary_faults import restored_backend_flags
from cgeval.core.planted_bugs import PlantedBug, VecFault
from cgeval.core.ports import BackendName, BitwisePair, MemorySink, RunResult

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device"),
]

_SEEDS = [0, 1]


def _train(backend: VectorizedBackend | VectorizedCanaryBackend) -> RunResult:
    return backend.train(_SEEDS, MemorySink())


def test_the_canary_trainer_with_no_fault_is_the_normal_trainer_bit_for_bit() -> None:
    normal = _train(VectorizedBackend(BackendName.VECTORIZED, GPU_SPEC, 500))
    canary = _train(VectorizedCanaryBackend(BackendName.VECTORIZED, GPU_SPEC, 500))

    assert BitwisePair.of(normal, canary).compare().max_ulp == 0
    assert normal.metrics.values.tobytes() == canary.metrics.values.tobytes()
    for seed in _SEEDS:
        for group in ("params", "adam_m", "adam_v"):
            left = getattr(normal.final_states[seed], group)
            right = getattr(canary.final_states[seed], group)
            assert all(torch.equal(left[k], right[k]) for k in left)


@pytest.mark.parametrize("bug", list(KILLERS), ids=lambda b: b.value)
def test_each_planted_fault_is_killed_by_its_check(bug: PlantedBug) -> None:
    killed, detail = KILLERS[bug]()

    assert killed, detail


def test_the_fault_enum_and_the_kill_wiring_cover_each_other() -> None:
    planted = {b for b in PlantedBug if b.vec_fault is not None}

    assert planted == set(KILLERS)
    assert all(b.expected_first_red is not None for b in planted)


def test_a_precision_fault_leaves_no_global_flag_behind() -> None:
    before = (
        torch.get_float32_matmul_precision(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
    )
    with restored_backend_flags():
        _train(
            VectorizedCanaryBackend(
                BackendName.VECTORIZED, GPU_SPEC, 500, VecFault.TF32_MATMUL_AND_CUDNN
            )
        )
        _train(
            VectorizedCanaryBackend(BackendName.VECTORIZED, GPU_SPEC, 500, VecFault.FASTMATH_MATMUL)
        )
    after = (
        torch.get_float32_matmul_precision(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
    )

    assert after == before
