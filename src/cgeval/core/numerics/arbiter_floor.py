"""The absolute floor of the S4 arbiter for each tensor of one step (ADR-0002 point 6).

A float32 result carries an error set by the size of its operands, not of its own value: a
near-zero element of a sum of large terms is still off by about one ulp of the large terms. So the
floor is ``k`` ulps of the scale the tensor was computed at:

- loss and logits: the tensor's own largest value;
- gradients: the largest gradient in the step (a gradient that is zero in exact arithmetic, such
  as the attention key bias, is pure rounding noise at that scale);
- gradients also get the change a ReLU gate flip can cause (a pre-activation within fp32 noise of
  zero is positive in one lane and negative in another, and the flip costs a whole sample's
  gradient, not an ulp);
- parameters: the largest parameter, plus ``arbiter_adam_lr_factor * lr`` on the elements whose
  gradient is rounding noise, because Adam turns noise of any size into an lr-sized step;
- AdamW moments: the largest value of that moment in the step (``k`` of the gradients), plus the
  gradient floor ``dg`` carried through the update: ``(1 - beta1) * dg`` for m and
  ``(1 - beta2) * dg * (2|g| + dg)`` for v.

``k`` is measured on correct code (``MarginPolicy.arbiter_k_*``); a fault smaller than the floor
is below fp32 rounding noise and no fp32 comparison can see it.
"""

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from cgeval.core.numerics.margins import MarginPolicy

__all__ = ["moment_floors", "step_floors"]

_GRAD = "grad."
_PARAM = "param."
_ADAM_M = "adam_m."
_ADAM_V = "adam_v."


def _ulp32(value: float) -> float:
    return float(np.spacing(np.float32(value)))


def _scale(ref: Mapping[str, NDArray[np.float64]], prefix: str) -> float:
    return max(float(np.abs(v).max()) for n, v in ref.items() if n.startswith(prefix))


def moment_floors(
    ref: Mapping[str, NDArray[np.float64]],
    grad_floors: Mapping[str, NDArray[np.float64]],
    betas: tuple[float, float],
    policy: MarginPolicy,
) -> dict[str, NDArray[np.float64]]:
    """The floors of every ``adam_m.<name>`` and ``adam_v.<name>`` in the fp64 reference ``ref``.

    ``grad_floors`` holds ``grad.<name>`` floors from :func:`step_floors`; ``betas`` is
    (beta1, beta2).
    """
    beta1, beta2 = betas
    ulps = {p: policy.arbiter_k_grad * _ulp32(_scale(ref, p)) for p in (_ADAM_M, _ADAM_V)}
    floors: dict[str, NDArray[np.float64]] = {}
    for name, value in ref.items():
        if name.startswith(_ADAM_M):
            dg = grad_floors[_GRAD + name[len(_ADAM_M) :]]
            floors[name] = ulps[_ADAM_M] + (1.0 - beta1) * dg
        elif name.startswith(_ADAM_V):
            grad_name = _GRAD + name[len(_ADAM_V) :]
            dg = grad_floors[grad_name]
            change = dg * (2.0 * np.abs(ref[grad_name]) + dg)
            floors[name] = np.full(value.shape, ulps[_ADAM_V]) + (1.0 - beta2) * change
    return floors


def step_floors(
    ref: Mapping[str, NDArray[np.float64]],
    lr: float,
    policy: MarginPolicy,
    flip: Mapping[str, NDArray[np.float64]],
) -> dict[str, NDArray[np.float64]]:
    """The positive per-element floor for every tensor name in the fp64 reference ``ref``.

    ``flip`` is the gradient change a ReLU gate flip can cause (``_s4_kink``), keyed like ``ref``
    by ``grad.<name>``; it widens that gradient's floor, and a parameter whose gradient it
    widens gets the Adam allowance in proportion ``min(1, flip / |gradient|)``, because Adam
    passes a gradient change into the step in that proportion.
    """
    grad_ulp, param_ulp = _ulp32(_scale(ref, _GRAD)), _ulp32(_scale(ref, _PARAM))
    k_own = {"loss": policy.arbiter_k_loss, "logits": policy.arbiter_k_logits}
    floors: dict[str, NDArray[np.float64]] = {}
    for name, value in ref.items():
        if name in k_own:
            floors[name] = np.full(value.shape, k_own[name] * _ulp32(float(np.abs(value).max())))
        elif name.startswith(_GRAD):
            floors[name] = (
                policy.arbiter_k_grad * grad_ulp + policy.arbiter_flip_factor * flip[name]
            )
        else:
            grad_name = _GRAD + name[len(_PARAM) :]
            # Adam's step is about lr * g / |g|: a gradient change d moves it by about lr * d / |g|,
            # at most lr. So the allowance is lr-sized where the gradient is rounding noise, and
            # shrinks in proportion where the flip is small against the gradient. A lane that
            # skips an update changes no gradient, gets no allowance, and is caught.
            g = np.abs(ref[grad_name])
            noise_g = policy.arbiter_noise_grad_ulps * grad_ulp
            share = np.minimum(1.0, flip[grad_name] / np.maximum(g, noise_g))
            share = np.where(g <= noise_g, 1.0, share)
            floors[name] = policy.arbiter_k_param * param_ulp + (
                policy.arbiter_adam_lr_factor * lr * share
            )
    return floors
