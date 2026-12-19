"""S2 per-op parity on the real CPU: five agreeing model shapes and five planted op faults.

Nothing is faked: ``run_s2`` runs the real op-isolated harness (``torch.einsum``, ``torch.softmax``,
``torch.optim.AdamW`` against ``core.fastmath``) on the CPU. The failing cases plant one fault in
the real torch function the harness uses as its oracle or its input, so the op disagrees with its
derived margin. Oracle (``playbook_test_strategy.md`` Sec 3 step 5): differential (two
implementations of one op) and metamorphic (a changed op must change the verdict).
"""

from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager
from typing import cast
from unittest.mock import patch

import pytest
import torch

from cgeval.adapters.backends.eager import EagerBackend
from cgeval.app.api import NANDA_SPEC
from cgeval.app.eval_train import StageEvent, TrainContext
from cgeval.app.record import RunRecord
from cgeval.app.stages.s2_per_op import run_s2
from cgeval.core.env_rules import EnvPin
from cgeval.core.ports import BackendName
from cgeval.core.spec import ModelSpec, OptimSpec, RunSpec, SeedPlan
from cgeval.core.verdicts import Stage, Verdict
from real_faults import optimizer_never_steps, optimizer_nudged

_OPTIM = OptimSpec(lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=1.0)


class _Sink:
    def on_event(self, event: StageEvent) -> None:
        del event


def _s2(model: ModelSpec, optim: OptimSpec = _OPTIM) -> tuple[Verdict, str]:
    spec = RunSpec(model, optim, 0.3, 10, 5, 5)
    ctx = TrainContext(
        spec=spec,
        seeds=SeedPlan(),
        backends={BackendName.CPU: EagerBackend(BackendName.CPU, spec, 500)},
        record=RunRecord(),
        progress=_Sink(),
        persist=lambda rec: None,
        env_pin=EnvPin(torch_version="2.0", driver_major_min=500),
        clocks_locked=False,
    )
    (v,) = run_s2(ctx, (BackendName.CPU,))
    assert v.stage is Stage.S2_PER_OP
    return v.verdict, v.reason


_SHAPES = [
    NANDA_SPEC.model,
    ModelSpec(p=113, d_model=64, n_heads=4, d_mlp=256),
    ModelSpec(p=113, d_model=32, n_heads=2, d_mlp=64),
    ModelSpec(p=113, d_model=128, n_heads=8, d_mlp=512),
    ModelSpec(p=113, d_model=256, n_heads=8, d_mlp=1024),
]


@pytest.mark.parametrize("model", _SHAPES)
def test_s2_parity_every_real_op_is_within_its_margin_for_any_model_shape(model: ModelSpec) -> None:
    verdict, reason = _s2(model)
    assert verdict is Verdict.PASS, reason


@contextmanager
def _torch_fn_scaled(name: str, only_equation: str | None = None) -> Generator[None]:
    """The real ``torch.<name>``, its output scaled by one part in 1e4 (optionally one einsum)."""
    real = cast(Callable[..., torch.Tensor], getattr(torch, name))

    def scaled(*args: object, **kwargs: object) -> torch.Tensor:
        out = real(*args, **kwargs)
        if only_equation is not None and args[0] != only_equation:
            return out
        return out * (1.0 + 1e-4)

    with patch.object(torch, name, scaled):
        yield


_FAULTS: dict[str, Callable[[], AbstractContextManager[None]]] = {
    "einsum_scaled": lambda: _torch_fn_scaled("einsum"),
    "attn_scores_einsum_scaled": lambda: _torch_fn_scaled("einsum", "bhd,bphd->bph"),
    "softmax_scaled": lambda: _torch_fn_scaled("softmax"),
    "adamw_nudged": lambda: optimizer_nudged(1e-4),
    "adamw_never_steps": optimizer_never_steps,
}


@pytest.mark.parametrize("fault", sorted(_FAULTS))
def test_s2_parity_a_planted_fault_in_a_real_op_fails_the_stage(fault: str) -> None:
    with _FAULTS[fault]():
        verdict, reason = _s2(_SHAPES[0])
    assert verdict is Verdict.FAIL, reason
