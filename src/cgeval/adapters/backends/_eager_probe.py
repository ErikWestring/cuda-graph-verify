"""The eager lane's metric row and state snapshots, read off a live oracle and its AdamW.

``MetricProbe`` keeps a one-seed ``VecAdamW`` view (its ``BatchedFSM`` has one seed) so the
source's in-graph recorders and phase machine fill the eager row exactly as they fill the
vectorized and cudagraph rows. The view never steps: each record copies the oracle's parameters
and ``exp_avg_sq`` into it first.
"""

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from transformer_lens import HookedTransformer

from cgeval.adapters._src_train_loop import StepOutputs
from cgeval.core.errors import BackendError
from cgeval.core.fastmath import VecAdamW
from cgeval.core.metrics import MetricName, record_metrics
from cgeval.core.ports import TrainState
from cgeval.core.spec import OptimSpec

__all__ = ["MetricProbe", "grad_of", "train_state"]


def grad_of(name: str, p: Tensor) -> Tensor:
    """The gradient ``train_step`` left on ``p``; raise if the step left none."""
    if p.grad is None:
        raise BackendError(f"parameter {name} has no gradient after the step")
    return p.grad.detach()


def _moment(optimizer: torch.optim.AdamW, p: Tensor, key: str) -> Tensor:
    """AdamW's ``exp_avg`` or ``exp_avg_sq`` for ``p``; raise if the optimizer holds none."""
    value: object = optimizer.state[p].get(key)
    if not isinstance(value, Tensor):
        raise BackendError(f"AdamW state has no tensor {key!r} for a parameter")
    return value


def train_state(model: HookedTransformer, optimizer: torch.optim.AdamW, step: int) -> TrainState:
    """Parameters and AdamW moments at ``step``, cloned to CPU."""
    named = dict(model.named_parameters())
    return TrainState(
        params={k: p.detach().cpu().clone() for k, p in named.items()},
        adam_m={k: _moment(optimizer, p, "exp_avg").cpu().clone() for k, p in named.items()},
        adam_v={k: _moment(optimizer, p, "exp_avg_sq").cpu().clone() for k, p in named.items()},
        step=step,
    )


@dataclass
class MetricProbe:
    """Fills one metric row per record from the oracle, its optimizer and the step outputs."""

    view: VecAdamW

    @classmethod
    def create(cls, model: HookedTransformer, optim: OptimSpec) -> "MetricProbe":
        """A one-seed view shaped like ``model``."""
        stacked = {k: p.detach().unsqueeze(0).clone() for k, p in model.named_parameters()}
        return cls(VecAdamW.create(stacked, optim))

    def _tensors(self) -> dict[str, Tensor]:
        """Every tensor the probe carries between steps, under a stable key."""
        view = self.view
        found = {"step_t": view.step_t}
        found.update({f"fsm.{k}": t for k, t in vars(view.fsm).items() if isinstance(t, Tensor)})
        found.update({f"mem_grad.{k}": t for k, t in view.mem_grad.items()})
        return found

    def state(self) -> dict[str, Tensor]:
        """The phase machine and latched gradients as CPU tensors, loadable with weights_only."""
        return {k: t.detach().cpu().clone() for k, t in self._tensors().items()}

    def load_state(self, saved: dict[str, Tensor]) -> None:
        """Restore what ``state`` returned; raise if the saved keys do not match this probe."""
        live = self._tensors()
        if saved.keys() != live.keys():
            raise BackendError("checkpoint probe state does not match this run's probe")
        with torch.no_grad():
            for k, t in live.items():
                t.copy_(saved[k])

    def tick(self) -> None:
        """Advance the phase machine's step clock; call once per training step."""
        self.view.fsm.tick()

    def record(
        self,
        model: HookedTransformer,
        optimizer: torch.optim.AdamW,
        out: StepOutputs,
        test: tuple[float, float],
    ) -> NDArray[np.float32]:
        """Update the phase machine, run the source recorders, return the row as float32."""
        named = dict(model.named_parameters())
        grads = {k: grad_of(k, p).unsqueeze(0) for k, p in named.items()}
        with torch.no_grad():
            for k, p in named.items():
                self.view.params[k].copy_(p.detach().unsqueeze(0))
                self.view.v[k].copy_(_moment(optimizer, p, "exp_avg_sq").unsqueeze(0))
        device = self.view.static_row.device
        test_loss, test_acc = test
        fsm = self.view.fsm
        fsm.update(
            torch.tensor([out.acc], device=device),
            torch.tensor([test_acc], device=device),
            torch.tensor([out.loss], device=device),
        )
        record_metrics(self.view, grads)
        head = (out.loss, out.acc, test_loss, test_acc)
        row = self.view.static_row[0]
        row[: MetricName.PHASE_CODE].copy_(torch.tensor(head, device=device))
        row[MetricName.PHASE_CODE].copy_(fsm.phase_code[0])
        row[MetricName.WD_MULT].copy_(fsm.wd_mult[0])
        values: NDArray[np.float32] = row.cpu().numpy().copy()
        return values
