"""Re-measure the S4 floor constants for loss and logits: eager GPU vs the fp64 step, in fp32 ulps.

For each probe seed and each check step (1, 2, 10, 100) the fp64 stepper and the eager GPU trainer
take one step from the same CPU-reference state. For loss and logits the script prints the worst
absolute difference in fp32 ulps of the class's scale (the arbiter's floor scale), next to the
policy's constant and the ratio constant / worst. A constant below 1x its worst case would fail
correct GPU code. The gradient and parameter floors add the gate-flip and Adam allowances computed
inside S4, so their raw differences are not comparable and are not measured here.

Usage (4090 only): CUDA_VISIBLE_DEVICES=0 uv run python utils/measure_s4_floors.py [--seeds 8]
"""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import torch

from cgeval.app.api import NANDA_SPEC
from cgeval.app.registry import build_backend, build_fp64_reference
from cgeval.app.stages.s4_one_step import _states_before
from cgeval.core.numerics.margins import MarginPolicy
from cgeval.core.oracle_model import make_oracle
from cgeval.core.ports import BackendName, TrainState
from cgeval.core.spec import RunSpec, SeedPlan
from cgeval.core.step_repeat import named_tensors

_STEPS: tuple[int, ...] = (1, 2, 10, 100)
_CLASSES: tuple[str, ...] = ("loss", "logits")


def _constants(policy: MarginPolicy) -> dict[str, float]:
    return {
        "loss": policy.arbiter_k_loss,
        "logits": policy.arbiter_k_logits,
    }


def _initial_state(spec: RunSpec, seed: int) -> TrainState:
    params = {k: p.detach().clone() for k, p in make_oracle(spec.model, seed).named_parameters()}
    zeros = {k: torch.zeros_like(p) for k, p in params.items()}
    return TrainState(params, zeros, {k: z.clone() for k, z in zeros.items()}, 0)


def _class_ulps(ref: dict[str, torch.Tensor], got: dict[str, torch.Tensor], cls: str) -> float:
    """Worst |gpu - cpu| of one tensor class, in fp32 ulps of the class's largest CPU value."""
    names = [n for n in ref if n.startswith(cls)]
    scale = max(float(ref[n].abs().max()) for n in names)
    ulp = float(np.spacing(np.float32(scale)))
    return max(float((got[n].cpu() - ref[n].cpu()).abs().max()) for n in names) / ulp


def _worst_ulps(n_seeds: int) -> dict[str, float]:
    spec = replace(NANDA_SPEC, n_steps=max(_STEPS), metrics_every_steps=1, flush_every_steps=1)
    seeds = SeedPlan.of(n_seeds)
    cpu = build_backend(BackendName.CPU, spec, seeds.split, None)
    gpu = build_backend(BackendName.EAGER_GPU, spec, seeds.split, None)
    fp64 = build_fp64_reference(spec, seeds.split)
    worst = dict.fromkeys(_CLASSES, 0.0)
    for seed in seeds.probe:
        for state in _states_before(cpu, _initial_state(spec, seed), _STEPS).values():
            ref, got = named_tensors(fp64.step_from(state)), named_tensors(gpu.step_from(state))
            for cls in _CLASSES:
                worst[cls] = max(worst[cls], _class_ulps(ref, got, cls))
    return worst


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=8)
    constants = _constants(MarginPolicy())
    print(f"{'class':8} {'worst (ulps)':>14} {'constant':>9} {'constant/worst':>15}")
    for cls, worst in _worst_ulps(parser.parse_args(argv).seeds).items():
        print(f"{cls:8} {worst:14.2f} {constants[cls]:9.0f} {constants[cls] / worst:15.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
