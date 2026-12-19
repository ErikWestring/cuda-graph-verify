"""The planted faults of the canary vectorized trainer, one small hook per fault.

``VectorizedCanaryBackend`` calls each hook with the fault it was given; every hook returns its
input untouched when the fault is not its own, so ``fault=None`` runs the normal trainer's code.
Global torch flags a fault flips are restored by ``restored_backend_flags``.
"""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import cache

import numpy as np
import torch

from cgeval.adapters._src_vec_capture import VecState
from cgeval.core.numerics.margins import MarginPolicy
from cgeval.core.numerics.op_harness import OpCase, bug_effects, build_op_cases
from cgeval.core.planted_bugs import PlantedBug, VecFault
from cgeval.core.spec import RunSpec

__all__ = [
    "NEAR_THRESHOLD_MARGINS",
    "FaultState",
    "apply_global_flags",
    "faulted_adamw",
    "faulted_forward",
    "faulted_grad",
    "load_after_capture",
    "near_threshold_delta",
    "near_threshold_effect",
    "restored_backend_flags",
]

type _Grads = dict[str, torch.Tensor]
type _Forward = Callable[[dict[str, torch.Tensor], torch.Tensor], torch.Tensor]
type _GradFn = Callable[..., tuple[_Grads, tuple[torch.Tensor, torch.Tensor]]]
type _AdamwFn = Callable[[VecState, _Grads], None]

KEY = "blocks.0.mlp.W_in"
NEAR_THRESHOLD_MARGINS = 5.0  # the planted arithmetic error, in units of the S2 AdamW margin
_LEAK_FRACTION = 0.05
_DROPOUT_P = 0.05
_RNG_SEED = 1234  # the fixed generator state
_AUTOCAST = {VecFault.BF16_AUTOCAST: torch.bfloat16, VecFault.FP16_AUTOCAST: torch.float16}
_ADAMW_CASE = "adamw_update"
_FLIPPED_MANTISSA_BIT = 22  # the top mantissa bit of a float32


@dataclass
class FaultState:
    """What the faults keep between hooks and what a check reads after the run."""

    delta: float = 0.0
    acc: _Grads = field(default_factory=dict[str, torch.Tensor])
    noise_probe: torch.Tensor | None = None
    baked: torch.Tensor | None = None
    lr_live: torch.Tensor | None = None
    noise_log: list[torch.Tensor] = field(default_factory=list[torch.Tensor])

    def reset(self) -> None:
        """Zero the accumulators the warmup filled."""
        for buffer in self.acc.values():
            buffer.zero_()


def faulted_forward(forward: _Forward, fault: VecFault | None) -> _Forward:
    """Run the forward under autocast for the two autocast faults."""
    dtype = _AUTOCAST.get(fault) if fault is not None else None
    if dtype is None:
        return forward

    def autocast_forward(params: dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=dtype):
            return forward(params, x).float()

    return autocast_forward


def _accumulate(grads: _Grads, st: FaultState) -> _Grads:
    """The gradient buffers are added to on every replay and never rewritten."""
    for name, g in grads.items():
        if name not in st.acc:
            st.acc[name] = torch.zeros_like(g)
        st.acc[name].add_(g)
    return dict(st.acc)


def _leak(grads: _Grads, st: FaultState) -> _Grads:
    """Seed 0's gradient also carries a share of every other seed's (a reduction over the seeds)."""
    out = dict(grads)
    leaked = grads[KEY].clone()
    leaked[0] = leaked[0] + _LEAK_FRACTION * leaked[1:].sum(0)
    out[KEY] = leaked
    return out


def _dropout(grads: _Grads, st: FaultState, draw: torch.Tensor) -> _Grads:
    if st.noise_probe is None:
        st.noise_probe = torch.zeros_like(draw)
    st.noise_probe.copy_(draw)
    out = dict(grads)
    out[KEY] = grads[KEY] * (draw >= _DROPOUT_P) / (1.0 - _DROPOUT_P)
    return out


def _baked_noise(grads: _Grads, st: FaultState) -> _Grads:
    """Dropout noise drawn once from a generator at a fixed state; every replay reads that draw.

    A generator that is not the graph's own is not advanced by a replay, so the mask is a constant
    of the captured step.
    """
    if st.baked is None:
        gen = torch.Generator(device=grads[KEY].device).manual_seed(_RNG_SEED)
        st.baked = torch.rand(grads[KEY].shape, device=grads[KEY].device, generator=gen)
    return _dropout(grads, st, st.baked)


def _graph_safe_noise(grads: _Grads, st: FaultState) -> _Grads:
    """The same noise from the default generator, whose offset a graph advances each replay."""
    return _dropout(grads, st, torch.rand_like(grads[KEY]))


_GRAD_FAULTS: dict[VecFault, Callable[[_Grads, FaultState], _Grads]] = {
    VecFault.GRADS_NOT_RESET: _accumulate,
    VecFault.CROSS_SEED_LEAK: _leak,
    VecFault.RNG_BAKED: _baked_noise,
    VecFault.GRAPH_SAFE_RNG_CONTROL: _graph_safe_noise,
}


def faulted_grad(batched_grad: _GradFn, fault: VecFault | None, st: FaultState) -> _GradFn:
    """The vmapped gradient with the fault's change applied to its output."""
    change = _GRAD_FAULTS.get(fault) if fault is not None else None
    if change is None:
        return batched_grad

    def faulted(
        params: dict[str, torch.Tensor], x: torch.Tensor, y: torch.Tensor
    ) -> tuple[_Grads, tuple[torch.Tensor, torch.Tensor]]:
        grads, aux = batched_grad(params, x, y)
        return change(grads, st), aux

    return faulted


def faulted_adamw(adamw: _AdamwFn, fault: VecFault | None, delta: float) -> _AdamwFn:
    """The AdamW step followed by a decay that is a hair too strong (``near_threshold_math``)."""
    if fault is not VecFault.NEAR_THRESHOLD_MATH:
        return adamw

    def stepped(vst: VecState, grads: _Grads) -> None:
        adamw(vst, grads)
        for p in vst.params.values():
            p.mul_(1.0 - delta)

    return stepped


def apply_global_flags(fault: VecFault | None) -> None:
    """Flip the global matmul flags a precision fault turns on, before capture."""
    matmul = torch.backends.cuda.matmul
    if fault is VecFault.TF32_ON:
        torch.set_float32_matmul_precision("high")
    elif fault is VecFault.TF32_MATMUL_AND_CUDNN:
        matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    elif fault is VecFault.FASTMATH_MATMUL:
        torch.set_float32_matmul_precision("medium")
        matmul.allow_bf16_reduced_precision_reduction = True
        matmul.allow_fp16_reduced_precision_reduction = True


@contextmanager
def restored_backend_flags() -> Generator[None]:
    """Put every global flag a fault may flip back to what it was, however the run ends."""
    matmul = torch.backends.cuda.matmul
    precision = torch.get_float32_matmul_precision()
    tf32, cudnn_tf32 = matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    bf16_red = matmul.allow_bf16_reduced_precision_reduction
    fp16_red = matmul.allow_fp16_reduced_precision_reduction
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(precision)
        matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32, cudnn_tf32
        matmul.allow_bf16_reduced_precision_reduction = bf16_red
        matmul.allow_fp16_reduced_precision_reduction = fp16_red


def load_after_capture(vst: VecState, fault: VecFault | None) -> None:
    """Load a new batch once the graph is captured: into the buffer, or by rebinding the name."""
    if fault is VecFault.LOAD_IN_PLACE_CONTROL:
        vst.train_x.copy_(vst.train_x.roll(1, 0))
        vst.train_y.copy_(vst.train_y.roll(1, 0))
    elif fault is VecFault.STALE_INPUT_POINTER:
        vst.train_x = vst.train_x.roll(1, 0)
        vst.train_y = vst.train_y.roll(1, 0)
    elif fault is VecFault.BIT_FLIP:
        _flip_weight_bit(vst)
    elif fault is VecFault.LABEL_MISALIGNED:
        vst.train_y.copy_(vst.train_y.roll(1, 0))  # labels shifted one row against the inputs


def _flip_weight_bit(vst: VecState) -> None:
    """Flip the top mantissa bit of one weight of seed 0, in place (a silent data corruption)."""
    bits = vst.params[KEY][0].view(-1).view(torch.int32)
    bits[0] ^= 1 << _FLIPPED_MANTISSA_BIT


@cache
def _adamw_case(spec: RunSpec) -> OpCase:
    cases = build_op_cases(spec.model, spec.optim, MarginPolicy())
    return next(c for c in cases if c.name == _ADAMW_CASE)


def near_threshold_delta(spec: RunSpec, margins: float = NEAR_THRESHOLD_MARGINS) -> float:
    """The relative decay error whose effect on the S2 AdamW case is ``margins`` margins."""
    case = _adamw_case(spec)
    bound = np.maximum(case.margin.probabilistic, 1e-30)
    return margins / float(np.max(np.abs(case.fast) / bound))


def near_threshold_effect(spec: RunSpec, delta: float) -> float:
    """The S2 AdamW case's own effect measure for the planted decay error, in margins."""
    case = _adamw_case(spec)
    bug = PlantedBug.VEC_NEAR_THRESHOLD_MATH
    return bug_effects(replace(case, bugs={bug: case.fast * (1.0 - delta)}))[bug]
