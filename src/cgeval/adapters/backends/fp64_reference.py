"""The fp64 reference step: the oracle's own training step, run in float64 on the CPU.

It is the arbiter's ground truth (ADR-0002 point 6). It reuses the eager backend's loss, data and
AdamW so the only difference from the fp32 oracle is the arithmetic precision.
"""

import torch

from cgeval.adapters._src_train_loop import train_step
from cgeval.adapters.backends._eager_probe import grad_of, train_state
from cgeval.core.oracle_model import make_oracle, make_oracle_optimizer, oracle_last_logits
from cgeval.core.ports import StepProbe, TrainState
from cgeval.core.spec import RunSpec
from cgeval.core.task import make_split

__all__ = ["Fp64Reference"]


class Fp64Reference:
    """One full-batch step from a ``TrainState`` in float64; every tensor of the probe is fp64."""

    def __init__(self, spec: RunSpec, split_seed: int) -> None:
        """Bind the run spec and the seed of the train/test split."""
        self._spec = spec
        split = make_split(spec.model.p, spec.train_fraction, split_seed)
        self._x = split.train_inputs
        self._y = split.train_labels

    def step_from(self, state: TrainState) -> StepProbe:
        """Load ``state`` as float64, take one step, return the probe as CPU float64 tensors."""
        model = make_oracle(self._spec.model, 0, "cpu").double()
        with torch.no_grad():
            for name, p in model.named_parameters():
                p.copy_(state.params[name].double())
        optimizer = make_oracle_optimizer(model, self._spec.optim)
        for name, p in model.named_parameters():
            optimizer.state[p] = {
                "step": torch.tensor(float(state.step), dtype=torch.float64),
                "exp_avg": state.adam_m[name].double().clone(),
                "exp_avg_sq": state.adam_v[name].double().clone(),
            }
        with torch.no_grad():
            logits = oracle_last_logits(model, self._x)
        out = train_step(model, optimizer, self._x, self._y, None)
        after = train_state(model, optimizer, state.step + 1)
        grads = {name: grad_of(name, p).clone() for name, p in model.named_parameters()}
        return StepProbe(
            loss=torch.tensor(out.loss, dtype=torch.float64),
            logits=logits,
            grads=grads,
            params_after=after.params,
            m_after=after.adam_m,
            v_after=after.adam_v,
        )
