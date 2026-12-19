"""Vmapped FASTMATH step similarity on the CPU (a tolerance): five states, five faults.

No fake step: the reference is the real eager CPU ``step_from`` and the subject is the backend's
own vmapped ``step_from`` (moved to the CPU as in ``test_vectorized_step_on_cpu``). The agreeing
cases vary the training seed that produced the state and the model shape. The failing cases build
the vmapped step from a different optimizer spec or run it under a scaled softmax, so its loss,
gradients or updated parameters must leave the float32 band. Oracle
(``playbook_test_strategy.md`` Sec 3 step 5): differential (vmapped vs eager) and metamorphic.
"""

from collections.abc import Callable, Generator
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from typing import cast
from unittest.mock import patch

import pytest
import torch

from cgeval.adapters.backends import vectorized
from cgeval.adapters.backends.eager import EagerBackend
from cgeval.adapters.backends.vectorized import VectorizedBackend
from cgeval.app.api import NANDA_SPEC
from cgeval.core.ports import BackendName, MemorySink, StepProbe
from cgeval.core.spec import ModelSpec, OptimSpec, RunSpec

_OPTIM = OptimSpec(lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=1.0)
_SPLIT = 500
_N_TRAIN = 50  # 0.3 * p**2 = 50 training examples
_U = 2.0**-24
# Loss and gradients: a heuristic limit gamma_n = n*u/(1-n*u), the form of the inner-product
# constant (Higham, Accuracy and Stability of Numerical Algorithms, Sec. 3.1), checked against
# the measured
# configurations and not a proven forward error bound. The loss is limited relatively, the gradients
# normwise (max error over every tensor <= gamma_n * max |gradient| over every tensor; a per-tensor
# limit is unsound because some tensors are near zero). n = accumulated reduction length of one
# forward and backward path: 2*(5*d_model + d_mlp) + 2*d_model + n_train. Measured on good code
# over 32 states (4 shapes x 8 seeds): loss error 4.8e-7, normwise gradient error 1.1e-6; a softmax
# scale of 1e-3 gives loss error 4.2e-5 and normwise gradient error 0.19, both above the limit.
# Updated parameters: Adam's update m/(sqrt(v)+eps) amplifies gradient noise on near-zero entries,
# so no rounding bound is derived; the limit is the measured level (largest legitimate difference
# 4.8e-6, absolute, rtol=0) rounded up to 1e-5. Weakness: an optimizer setting changed by 1% moves
# the update below that level and is not detected; only larger changes are.
_PARAM_ATOL = 1e-5


def _spec(d_model: int = 32, n_heads: int = 4, optim: OptimSpec = _OPTIM) -> RunSpec:
    return RunSpec(
        ModelSpec(p=NANDA_SPEC.model.p, d_model=d_model, n_heads=n_heads, d_mlp=2 * d_model),
        optim,
        0.3,
        20,
        5,
        10,
    )


def _unpinned(zeros: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    def _zeros(*size: int, pin_memory: bool = False, **kwargs: object) -> torch.Tensor:
        del pin_memory
        return zeros(*size, **kwargs)

    return _zeros


@contextmanager
def _on_cpu() -> Generator[None]:
    with (
        patch.object(vectorized, "_DEVICE", "cpu"),
        patch.object(torch, "zeros", _unpinned(torch.zeros)),
    ):
        yield


@contextmanager
def _softmax_scaled() -> Generator[None]:
    real = cast(Callable[..., torch.Tensor], torch.Tensor.softmax)

    def scaled(*args: object, **kwargs: object) -> torch.Tensor:
        return real(*args, **kwargs) * (1.0 + 1e-3)

    with patch.object(torch.Tensor, "softmax", scaled):
        yield


def _gamma(n: float) -> float:
    return n * _U / (1.0 - n * _U)


def _agrees(vec: StepProbe, eager: StepProbe, spec: RunSpec, n_train: int) -> bool:
    model = spec.model
    n = 2 * (5 * model.d_model + model.d_mlp) + 2 * model.d_model + n_train
    if float((vec.loss - eager.loss).abs()) > _gamma(n) * float(eager.loss.abs()):
        return False
    grad_scale = max(float(g.abs().max()) for g in eager.grads.values())
    grad_gap = max(float((vec.grads[k] - g).abs().max()) for k, g in eager.grads.items())
    if grad_gap > _gamma(n) * grad_scale:
        return False
    return all(
        torch.allclose(vec.params_after[k], v, atol=_PARAM_ATOL, rtol=0.0)
        for k, v in eager.params_after.items()
    )


def _compare(train_seed: int, subject: RunSpec, state_spec: RunSpec, fault: bool = False) -> bool:
    cpu = EagerBackend(BackendName.CPU, state_spec, _SPLIT)
    state = cpu.train([train_seed], MemorySink()).final_states[train_seed]
    eager = cpu.step_from(state)
    with _on_cpu(), _softmax_scaled() if fault else nullcontext():
        vec = VectorizedBackend(BackendName.VECTORIZED, subject, _SPLIT).step_from(state)
    return _agrees(vec, eager, state_spec, _N_TRAIN)


@pytest.mark.parametrize(
    ("train_seed", "d_model", "n_heads"),
    [(0, 32, 4), (1, 32, 4), (2, 32, 4), (3, 48, 6), (4, 16, 2)],
)
def test_vectorized_similarity_the_vmapped_step_tracks_eager_for_any_state_and_shape(
    train_seed: int, d_model: int, n_heads: int
) -> None:
    spec = _spec(d_model, n_heads)
    assert _compare(train_seed, spec, spec)


def test_vectorized_similarity_a_scaled_softmax_in_the_vmapped_step_is_caught() -> None:
    spec = _spec()
    assert not _compare(0, spec, spec, fault=True)


@pytest.mark.parametrize(
    "change", [{"lr": 2e-3}, {"beta2": 0.9}, {"weight_decay": 0.1}, {"eps": 1e-4}], ids=str
)
def test_vectorized_similarity_a_vmapped_step_built_from_another_optimizer_is_caught(
    change: dict[str, float],
) -> None:
    other = _spec(optim=replace(_OPTIM, **change))
    assert not _compare(0, other, _spec())
