import torch

from cgeval.adapters.backends.eager import EagerBackend
from cgeval.adapters.backends.fp64_reference import Fp64Reference
from cgeval.app.api import NANDA_SPEC
from cgeval.core.oracle_model import make_oracle
from cgeval.core.ports import BackendName, TrainState
from cgeval.core.spec import OptimSpec, RunSpec

_SPEC = RunSpec(
    NANDA_SPEC.model,
    OptimSpec(lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=1.0),
    0.3,
    4,
    2,
    2,
)


def _state() -> TrainState:
    model = make_oracle(_SPEC.model, 0)
    params = {k: p.detach().clone() for k, p in model.named_parameters()}
    zeros = {k: torch.zeros_like(p) for k, p in params.items()}
    return TrainState(params, zeros, {k: z.clone() for k, z in zeros.items()}, 0)


def test_the_fp64_step_is_float64_and_close_to_the_fp32_oracle_step() -> None:
    state = _state()
    ref = Fp64Reference(_SPEC, 500).step_from(state)
    eager = EagerBackend(BackendName.CPU, _SPEC, 500).step_from(state)
    assert ref.logits.dtype == torch.float64
    assert ref.loss.dtype == torch.float64
    # Measured fp64 vs fp32 step: loss 3.9e-7, gradient 1.7e-8 (max |grad| 0.06); the limits are
    # absolute (rtol=0) and sit 25x (loss) and 600x (gradient) above the measurement.
    assert abs(float(ref.loss) - float(eager.loss)) < 1e-5
    for name, grad in ref.grads.items():
        assert grad.dtype == torch.float64
        torch.testing.assert_close(grad.float(), eager.grads[name], atol=1e-5, rtol=0.0)
