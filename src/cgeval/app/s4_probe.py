"""S4's worst error/bound for a CPU lane with one thing off by a relative size delta.

The lane under test is the eager CPU trainer with an AdamW setting, (``one_weight``) the largest
element of the first weight tensor before the step, or (``softmax``) the first layer's attention
pattern scaled by 1 + delta inside the step. The reference and the fp64 stepper keep the truth.
delta = 0 gives the noise floor; S4 fails when the worst error/bound exceeds 1. For the betas,
delta scales 1 - beta, which keeps the value inside [0, 1). Used by the S4 canary and by
``scripts/measure_s4_detection_floor.py``.
"""

from collections.abc import Sequence
from dataclasses import replace

import torch
from transformer_lens import HookedTransformer
from transformer_lens.hook_points import HookFunction, HookPoint

from cgeval.adapters.backends.eager import EagerBackend
from cgeval.app.eval_train import StageEvent, TrainContext
from cgeval.app.record import RunRecord
from cgeval.app.registry import build_backend, build_fp64_reference
from cgeval.app.stages.s4_one_step import run_s4
from cgeval.core.env_rules import EnvPin
from cgeval.core.ports import (
    BackendName,
    Capabilities,
    MetricSink,
    RunResult,
    StepProbe,
    TrainerBackend,
    TrainState,
)
from cgeval.core.spec import OptimSpec, RunSpec, SeedPlan

__all__ = ["ONE_WEIGHT", "SOFTMAX", "off_by", "worst_ratio"]

ONE_WEIGHT = "one_weight"
SOFTMAX = "softmax"
_PLANTED = BackendName("planted")


class _Quiet:
    def on_event(self, event: StageEvent) -> None:
        pass


def off_by(optim: OptimSpec, setting: str, delta: float) -> OptimSpec:
    """``optim`` with one AdamW setting off by the relative size ``delta``."""
    match setting:
        case "lr":
            return replace(optim, lr=optim.lr * (1 + delta))
        case "weight_decay":
            return replace(optim, weight_decay=optim.weight_decay * (1 + delta))
        case "eps":
            return replace(optim, eps=optim.eps * (1 + delta))
        case "beta1":
            return replace(optim, beta1=1 - (1 - optim.beta1) * (1 + delta))
        case "beta2":
            return replace(optim, beta2=1 - (1 - optim.beta2) * (1 + delta))
        case _:
            raise ValueError(f"unknown optimizer setting: {setting}")


class _NudgedWeight:
    """A trainer that steps from a state with one weight off by a relative size ``delta``."""

    def __init__(self, inner: TrainerBackend, delta: float) -> None:
        self._inner = inner
        self._delta = delta
        self.name = inner.name

    def capabilities(self) -> Capabilities:
        return self._inner.capabilities()

    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:
        return self._inner.train(seeds, sink)

    def step_from(self, state: TrainState) -> StepProbe:
        name = next(iter(state.params))
        weight = state.params[name].clone()
        flat = weight.view(-1)
        largest = int(flat.abs().argmax())
        flat[largest] *= 1 + self._delta
        return self._inner.step_from(replace(state, params={**state.params, name: weight}))


class _ScaledSoftmax(EagerBackend):
    """The CPU trainer with the first layer's attention pattern scaled by ``1 + delta``."""

    def __init__(self, spec: RunSpec, split_seed: int, delta: float) -> None:
        super().__init__(BackendName.CPU, spec, split_seed)
        self._delta = delta

    def _load(self, state: TrainState) -> tuple[HookedTransformer, torch.optim.AdamW]:
        model, optimizer = super()._load(state)
        model.hook_dict["blocks.0.attn.hook_pattern"].add_hook(_scale(1 + self._delta))
        return model, optimizer


def _scale(factor: float) -> HookFunction:
    def scaled(tensor: torch.Tensor, *, hook: HookPoint) -> torch.Tensor:
        return tensor * factor

    return scaled


def _planted_lane(spec: RunSpec, setting: str, delta: float, split_seed: int) -> TrainerBackend:
    if setting == SOFTMAX:
        return _ScaledSoftmax(spec, split_seed, delta)
    if setting == ONE_WEIGHT:
        return _NudgedWeight(build_backend(BackendName.CPU, spec, split_seed), delta)
    planted = replace(spec, optim=off_by(spec.optim, setting, delta))
    return build_backend(BackendName.CPU, planted, split_seed)


def worst_ratio(spec: RunSpec, setting: str, delta: float, seeds: SeedPlan) -> float:
    """S4's worst error/bound for a lane with ``setting`` off by the relative size ``delta``."""
    ctx = TrainContext(
        spec=spec,
        seeds=seeds,
        backends={
            BackendName.CPU: build_backend(BackendName.CPU, spec, seeds.split),
            _PLANTED: _planted_lane(spec, setting, delta, seeds.split),
        },
        record=RunRecord(),
        progress=_Quiet(),
        persist=lambda record: None,
        env_pin=EnvPin(torch_version="0", driver_major_min=0),
        clocks_locked=False,
        step_reference=build_fp64_reference(spec, seeds.split),
    )
    (verdict,) = run_s4(ctx, (_PLANTED,))
    return verdict.measured["worst_err_over_bound"]
