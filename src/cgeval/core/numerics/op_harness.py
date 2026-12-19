"""OpCase and the op-isolated runner: the same inputs go to both sides of every op.

The oracle side is the plain PyTorch form of an op (``einsum``, ``softmax``, ``torch.optim.AdamW``);
the fast side is the FASTMATH form the vectorized backends run (mul-sum attention, flattened GEMMs,
the in-place AdamW step). Each case also carries the planted-bug variants that act on that op, so
the verdict can say both "within the derived margin" and "every bug is at least 10 margins away".
All differences are divided by the elementwise margin, so ``margin_rel`` of every row is 1.
"""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from cgeval.core.fastmath import VecAdamW
from cgeval.core.numerics.margins import Margin, MarginPolicy, OpCheck, OpKind
from cgeval.core.numerics.op_checks import OpChecks
from cgeval.core.planted_bugs import PlantedBug
from cgeval.core.spec import ModelSpec, OptimSpec
from cgeval.core.torch_calls import optimizer_step

__all__ = ["OpCase", "bug_effects", "build_op_cases", "check_op_case", "run_op_checks"]

type _F64 = NDArray[np.float64]

_BATCH = 64
# The softmax draw has a fixed length: its rounding extreme depends on the sample size, so tying it
# to n_heads made noise_ratio swing with the model shape.
_SOFTMAX_HEADS = 4
_ADAMW_STEP = 5
# The two roundings after the attention dot product: sqrt(d_head) to fp32, then the division.
_ATTN_SCALE_ROUNDINGS = 2
_FLOOR = 1e-30


@dataclass(frozen=True)
class OpCase:
    """One op's two outputs on identical inputs, its bug variants and its derived margin."""

    name: str
    margin: Margin
    oracle: _F64
    fast: _F64
    bugs: Mapping[PlantedBug, _F64]


def _f64(t: Tensor) -> _F64:
    return t.detach().cpu().to(torch.float64).numpy()


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _randn(g: torch.Generator, *shape: int, scale: float = 1.0) -> Tensor:
    return torch.randn(*shape, generator=g, dtype=torch.float32) * scale


def _attn_scores(m: ModelSpec, policy: MarginPolicy, device: str) -> OpCase:
    g = _gen(1)
    q = _randn(g, _BATCH, m.n_heads, m.d_head)
    k = _randn(g, _BATCH, m.n_ctx, m.n_heads, m.d_head)
    oracle = torch.einsum("bhd,bphd->bph", q, k) / m.d_head**0.5
    qd, kd = q.to(device), k.to(device)
    mul_sum = (qd.unsqueeze(1) * kd).sum(-1)
    scale = (q.abs().to(torch.float64).unsqueeze(1) * k.abs().to(torch.float64)).sum(-1)
    n = m.d_head + _ATTN_SCALE_ROUNDINGS
    margin = policy.margin(OpKind.INNER_PRODUCT, n, oracle.numel(), scale.numpy() / m.d_head**0.5)
    return OpCase(
        "attn_scores",
        margin,
        _f64(oracle),
        _f64(mul_sum / m.d_head**0.5),
        {
            PlantedBug.MISSING_INV_SQRT_D_HEAD: _f64(mul_sum),
            PlantedBug.ATTN_SCALE_USES_D_MODEL: _f64(mul_sum / m.d_model**0.5),
        },
    )


def _attn_out_proj(m: ModelSpec, policy: MarginPolicy, device: str) -> OpCase:
    g = _gen(2)
    z = _randn(g, _BATCH, m.n_heads, m.d_head)
    w_o = _randn(g, m.n_heads, m.d_head, m.d_model, scale=m.d_model**-0.5)
    oracle = torch.einsum("bhd,hdm->bm", z, w_o)
    zd, wd = z.to(device), w_o.to(device)
    flat = wd.reshape(-1, m.d_model)
    scale = z.abs().to(torch.float64).reshape(_BATCH, -1) @ w_o.abs().to(torch.float64).reshape(
        -1, m.d_model
    )
    margin = policy.margin(
        OpKind.INNER_PRODUCT, m.n_heads * m.d_head, oracle.numel(), scale.numpy()
    )
    return OpCase(
        "attn_out_proj",
        margin,
        _f64(oracle),
        _f64(zd.reshape(_BATCH, -1) @ flat),
        {PlantedBug.HEAD_TRANSPOSED_W_O: _f64(zd.transpose(1, 2).reshape(_BATCH, -1) @ flat)},
    )


def _attn_softmax(m: ModelSpec, policy: MarginPolicy, device: str) -> OpCase:
    g = _gen(3)
    scores = _randn(g, _BATCH, m.n_ctx, _SOFTMAX_HEADS)
    oracle = torch.softmax(scores.transpose(1, 2), dim=-1).transpose(1, 2)
    sd = scores.to(device)
    masked = sd.clone()
    masked[:, -1] = float("-inf")
    probs = torch.softmax(scores.to(torch.float64), dim=1)
    below_max = scores.to(torch.float64)
    below_max = below_max.amax(dim=1, keepdim=True) - below_max
    shift = below_max + (probs * below_max).sum(dim=1, keepdim=True)
    margin = policy.softmax_margin(
        OpKind.SOFTMAX, m.n_ctx, np.zeros(probs.shape), probs.numpy(), shift.numpy()
    )
    return OpCase(
        "attn_softmax",
        margin,
        _f64(oracle),
        _f64(sd.softmax(dim=1)),
        {PlantedBug.MASK_OFF_BY_ONE: _f64(masked.softmax(dim=1))},
    )


class _AdamStart(NamedTuple):
    """One AdamW step's inputs: the parameter, its gradient and the two moment buffers."""

    p0: Tensor
    grad: Tensor
    m0: Tensor
    v0: Tensor


@dataclass(frozen=True)
class _AdamVariant:
    """The knobs one AdamW step is run with; a planted bug changes one of them."""

    beta2: float
    weight_decay: float
    step_before: float
    wd_mult: float
    eps: float


@dataclass(frozen=True)
class _AdamDraw:
    """Where in training an AdamW case sits and how big its draws are."""

    name: str
    seed: int
    step_before: float
    grad_scale: float
    moment_scale: float
    bug_variants: "_BugVariants"


type _BugVariants = Callable[[_AdamVariant, OptimSpec], dict[PlantedBug, _AdamVariant]]


def _adamw_fast(
    start: _AdamStart, optim: OptimSpec, device: str
) -> Callable[[_AdamVariant], Tensor]:
    def run(v: _AdamVariant) -> Tensor:
        state = VecAdamW.create(
            {"w": start.p0[None].clone().to(device)},
            OptimSpec(optim.lr, optim.beta1, v.beta2, v.eps, v.weight_decay),
        )
        state.m["w"].copy_(start.m0[None])
        state.v["w"].copy_(start.v0[None])
        state.step_t.fill_(v.step_before)
        state.fsm.wd_mult.fill_(v.wd_mult)
        state.step({"w": start.grad[None].to(device)})
        return state.params["w"][0]

    return run


def _adamw_oracle(start: _AdamStart, optim: OptimSpec, step_before: float) -> Tensor:
    p = torch.nn.Parameter(start.p0.clone())
    p.grad = start.grad.clone()
    opt = torch.optim.AdamW(
        [p],
        lr=optim.lr,
        betas=(optim.beta1, optim.beta2),
        eps=optim.eps,
        weight_decay=optim.weight_decay,
        foreach=False,
    )
    opt.state[p]["step"] = torch.tensor(step_before)
    opt.state[p]["exp_avg"] = start.m0.clone()
    opt.state[p]["exp_avg_sq"] = start.v0.clone()
    optimizer_step(opt)
    return p.detach()


def _adamw_case(
    m: ModelSpec,
    policy: MarginPolicy,
    optim: OptimSpec,
    device: str,
    draw: _AdamDraw,
) -> OpCase:
    g = _gen(draw.seed)
    shape = (m.d_model, m.d_mlp)
    p0 = _randn(g, *shape, scale=0.05)
    grad = _randn(g, *shape, scale=draw.grad_scale)
    m0 = _randn(g, *shape, scale=draw.moment_scale / 2)
    v0 = _randn(g, *shape, scale=draw.moment_scale).square()
    start = _AdamStart(p0, grad, m0, v0)
    run = _adamw_fast(start, optim, device)
    base = _AdamVariant(optim.beta2, optim.weight_decay, draw.step_before, 1.0, optim.eps)
    scale = np.full(shape, float(p0.abs().max()), dtype=np.float64)
    return OpCase(
        draw.name,
        policy.margin(OpKind.ADAMW, 1, p0.numel(), scale),
        _f64(_adamw_oracle(start, optim, draw.step_before)),
        _f64(run(base)),
        {bug: _f64(run(v)) for bug, v in draw.bug_variants(base, optim).items()},
    )


def _early_bugs(base: _AdamVariant, optim: OptimSpec) -> dict[PlantedBug, _AdamVariant]:
    return {
        PlantedBug.NO_WEIGHT_DECAY: replace(base, weight_decay=0.0),
        PlantedBug.WRONG_BETA2: replace(base, beta2=0.99),
        PlantedBug.STALE_STEP_COUNTER: replace(base, step_before=0.0),
        PlantedBug.BIAS_CORRECTION_OFF_BY_ONE: replace(base, step_before=base.step_before + 1.0),
        PlantedBug.ONE_SEED_WD_MULTIPLIER: replace(base, wd_mult=2.0),
    }


def _tiny_v_bugs(base: _AdamVariant, optim: OptimSpec) -> dict[PlantedBug, _AdamVariant]:
    return {PlantedBug.ADAMW_EPS_1E7: replace(base, eps=1e-7)}


def _late_step_bugs(base: _AdamVariant, optim: OptimSpec) -> dict[PlantedBug, _AdamVariant]:
    return {PlantedBug.WD_OFF_AFTER_5K: replace(base, weight_decay=0.0)}


# eps only matters where sqrt(v_hat) is of its size, so that case draws gradients and moments near
# 1e-9; weight decay running out is a step-index fault, so that case sits past step 5000.
_ADAM_DRAWS: tuple[_AdamDraw, ...] = (
    _AdamDraw("adamw_update", 4, float(_ADAMW_STEP - 1), 0.01, 0.01, _early_bugs),
    _AdamDraw("adamw_update_tiny_v", 5, float(_ADAMW_STEP - 1), 1e-9, 1e-9, _tiny_v_bugs),
    _AdamDraw("adamw_update_step_5k", 6, 5000.0, 0.01, 0.01, _late_step_bugs),
)


def _adamw(m: ModelSpec, policy: MarginPolicy, optim: OptimSpec, device: str) -> list[OpCase]:
    return [_adamw_case(m, policy, optim, device, d) for d in _ADAM_DRAWS]


def build_op_cases(
    model: ModelSpec, optim: OptimSpec, policy: MarginPolicy, device: str = "cpu"
) -> list[OpCase]:
    """Every op case; the fast side runs on ``device``, the oracle side always on CPU."""
    return [
        _attn_scores(model, policy, device),
        _attn_out_proj(model, policy, device),
        _attn_softmax(model, policy, device),
        *_adamw(model, policy, optim, device),
    ]


def _effect(bug: _F64, oracle: _F64, bound: _F64) -> float:
    return float(np.max(np.abs(bug - oracle) / bound))


def bug_effects(case: OpCase) -> dict[PlantedBug, float]:
    """Each planted bug's largest deviation from the oracle, in units of the elementwise margin."""
    bound = np.maximum(case.margin.probabilistic, _FLOOR)
    return {bug: _effect(out, case.oracle, bound) for bug, out in case.bugs.items()}


def check_op_case(case: OpCase, policy: MarginPolicy) -> OpCheck:
    """Grade one case with every difference expressed in units of its elementwise margin."""
    if not case.bugs:
        raise ValueError(f"op {case.name} has no planted bug to show the margin can fail")
    bound = np.maximum(case.margin.probabilistic, _FLOOR)
    deterministic = np.maximum(case.margin.deterministic, bound) / bound
    unit = Margin(
        case.margin.kind, case.margin.n, case.margin.lam, np.ones_like(bound), deterministic
    )
    measured = _effect(case.fast, case.oracle, bound)
    bug_min = min(_effect(out, case.oracle, bound) for out in case.bugs.values())
    if not math.isfinite(bug_min):
        raise ValueError(f"op {case.name} produced a non-finite bug effect")
    return policy.grade(op=case.name, margin=unit, measured_max=measured, bug_effect_min=bug_min)


def run_op_checks(
    model: ModelSpec, optim: OptimSpec, policy: MarginPolicy, device: str = "cpu"
) -> OpChecks:
    """Build every case on ``device`` and grade it."""
    cases = build_op_cases(model, optim, policy, device)
    return OpChecks(device=device, checks=tuple(check_op_case(c, policy) for c in cases))
