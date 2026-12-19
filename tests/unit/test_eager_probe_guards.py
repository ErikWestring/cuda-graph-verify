"""The eager probe's refusals, on a real oracle model and a real AdamW: good state, then bad."""

import pytest
import torch

from cgeval.adapters.backends._eager_probe import MetricProbe, grad_of, train_state
from cgeval.app.api import NANDA_SPEC
from cgeval.core.errors import BackendError
from cgeval.core.oracle_model import make_oracle, make_oracle_optimizer
from cgeval.core.spec import OptimSpec

_MODEL = NANDA_SPEC.model
_OPTIM = OptimSpec(lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=1.0)


def test_grad_of_returns_the_gradient_a_backward_pass_left() -> None:
    p = torch.nn.Parameter(torch.ones(3))
    p.grad = torch.full((3,), 2.0)
    assert float(grad_of("w", p).sum()) == 6.0


def test_grad_of_refuses_a_parameter_the_step_left_without_a_gradient() -> None:
    with pytest.raises(BackendError, match="no gradient"):
        _ = grad_of("w", torch.nn.Parameter(torch.ones(3)))


def test_train_state_refuses_an_optimizer_that_has_not_stepped() -> None:
    model = make_oracle(_MODEL, 0)
    optimizer = make_oracle_optimizer(model, _OPTIM)
    with pytest.raises(BackendError, match="AdamW state"):
        _ = train_state(model, optimizer, 0)


def test_a_probe_state_round_trips_and_a_foreign_state_is_refused() -> None:
    probe = MetricProbe.create(make_oracle(_MODEL, 0), _OPTIM)
    probe.load_state(probe.state())
    with pytest.raises(BackendError, match="does not match"):
        probe.load_state({"step_t": probe.state()["step_t"]})
