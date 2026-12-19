from dataclasses import replace

import numpy as np
import pytest
import torch
from torch.testing import assert_close

from cgeval.adapters.backends.eager import EagerBackend
from cgeval.app.api import NANDA_SPEC
from cgeval.core.arithmetic import Device, Impl, MatmulPrecision
from cgeval.core.errors import UnknownBackendError
from cgeval.core.metrics import MetricName
from cgeval.core.oracle_model import make_oracle
from cgeval.core.phase_fsm import Phase, phase_onsets
from cgeval.core.ports import BackendName, MemorySink, Role, TrainState
from cgeval.core.spec import OptimSpec, RunSpec

_MODEL = replace(NANDA_SPEC.model, p=23)  # contracts hold at any p; 113 took 5 s a test
_OPTIM = OptimSpec(lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=1.0)
_SPLIT_SEED = 500


def _spec(n_steps: int, every: int, flush: int) -> RunSpec:
    return RunSpec(_MODEL, _OPTIM, 0.3, n_steps, every, flush)


def _cpu(spec: RunSpec) -> EagerBackend:
    return EagerBackend(BackendName.CPU, spec, _SPLIT_SEED)


def test_cpu_lane_is_the_oracle_reference() -> None:
    caps = _cpu(_spec(2, 1, 1)).capabilities()
    assert caps.arithmetic.impl is Impl.ORACLE
    assert caps.arithmetic.device is Device.CPU
    assert caps.arithmetic.matmul is MatmulPrecision.FP32
    assert caps.role is Role.REFERENCE
    assert caps.host_sync_every_k is None


def test_a_non_eager_name_is_refused() -> None:
    with pytest.raises(UnknownBackendError):
        EagerBackend(BackendName.VECTORIZED, _spec(2, 1, 1), _SPLIT_SEED)


def test_train_streams_every_row_and_returns_the_run() -> None:
    spec = _spec(6, 2, 4)
    sink = MemorySink()
    run = _cpu(spec).train((0, 1), sink)
    assert run.metrics.values.shape == (2, 3, len(MetricName))
    assert run.metrics.steps.tolist() == [2, 4, 6]
    assert np.isfinite(run.metrics.values).all()
    assert [(w.seeds, w.steps.tolist()) for w in sink.windows] == [
        ((0,), [2, 4]),
        ((0,), [6]),
        ((1,), [2, 4]),
        ((1,), [6]),
    ]
    assert run.spec_digest == spec.digest()
    assert set(run.final_states) == {0, 1}
    assert run.final_states[0].step == 6
    assert run.phases.shape == (2, len(Phase))
    assert (run.phases[:, Phase.INIT] == 2).all()


def test_two_runs_of_one_seed_are_bitwise_equal() -> None:
    backend = _cpu(_spec(4, 2, 2))
    a = backend.train((3,), MemorySink())
    b = backend.train((3,), MemorySink())
    assert np.array_equal(a.metrics.values, b.metrics.values)
    for k, p in a.final_states[3].params.items():
        assert torch.equal(p, b.final_states[3].params[k])


def test_step_from_the_initial_state_is_the_first_training_step() -> None:
    spec = _spec(1, 1, 1)
    backend = _cpu(spec)
    trained = backend.train((7,), MemorySink()).final_states[7]
    params = {k: p.detach().clone() for k, p in make_oracle(_MODEL, 7).named_parameters()}
    zeros = {k: torch.zeros_like(p) for k, p in params.items()}
    probe = backend.step_from(TrainState(params, zeros, dict(zeros), step=0))
    for k, p in trained.params.items():
        assert torch.equal(probe.params_after[k], p), k
        assert torch.equal(probe.v_after[k], trained.adam_v[k]), k
    assert probe.logits.shape[1] == _MODEL.p
    assert torch.isfinite(probe.loss)


def test_the_metric_row_carries_the_step_loss_and_grad_norm() -> None:
    backend = _cpu(_spec(1, 1, 1))
    row = backend.train((7,), MemorySink()).metrics.values[0, 0]
    params = {k: p.detach().clone() for k, p in make_oracle(_MODEL, 7).named_parameters()}
    zeros = {k: torch.zeros_like(p) for k, p in params.items()}
    probe = backend.step_from(TrainState(params, zeros, dict(zeros), step=0))
    assert row[MetricName.TRAIN_LOSS] == probe.loss.item()
    grad_norm = torch.stack([(g * g).sum() for g in probe.grads.values()]).sum().sqrt()
    assert_close(torch.tensor(row[MetricName.GRAD_NORM]), grad_norm, rtol=0.0, atol=0.0)


def test_phase_onsets_are_the_first_recorded_step_at_or_past_each_phase() -> None:
    steps = np.array([10, 20, 30], dtype=np.int64)
    codes = np.array([[0, 1, 2], [0, 0, 0]], dtype=np.int64)
    onsets = phase_onsets(steps, codes)
    assert onsets.tolist() == [[10, 20, 30, -1, -1], [10, -1, -1, -1, -1]]
