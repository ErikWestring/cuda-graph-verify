"""Per-op margins from rounding-error analysis (ADR-0002 points 2-5 and 7).

An inner product of length n has a rounding error of at most ``min(2*lam*sqrt(n)*u, 2*gamma_n)``
times ``s = |X||Y|`` (Higham and Mary 2019, Thm 3.1), so the margin follows from the operation
and its operands. Every chosen constant lives in ``MarginPolicy``.
"""

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from cgeval.core.errors import MarginInputError

__all__ = ["Margin", "MarginPolicy", "OpCheck", "OpKind", "OpOutcome"]

type _F64 = NDArray[np.float64]


class OpKind(Enum):
    """One margin formula per kind."""

    INNER_PRODUCT = "inner_product"
    SOFTMAX = "softmax"
    LOG_SOFTMAX = "log_softmax"
    ADAMW = "adamw"
    EXACT = "exact"


class OpOutcome(Enum):
    """The verdict on one op (ADR-0002 points 5 and 7)."""

    WITHIN = "within"
    ASSUMPTION_VIOLATED = "assumption_violated"
    EXCEEDED = "exceeded"
    TOO_TIGHT = "too_tight"
    VACUOUS = "vacuous"


@dataclass(frozen=True)
class Margin:
    """Both bounds, kept so ASSUMPTION_VIOLATED can fall back to the deterministic one."""

    kind: OpKind
    n: int
    lam: float
    probabilistic: _F64
    deterministic: _F64


_SOFTMAX_KINDS = frozenset({OpKind.SOFTMAX, OpKind.LOG_SOFTMAX})


def _require_finite(values: _F64) -> None:
    if not np.isfinite(values).all():
        raise MarginInputError("non-finite operand scale")


class OpCheck(BaseModel):
    """One report row per op: the measured difference against its margin and the sensitivity."""

    # A zero measured difference gives an infinite ratio; strict JSON carries it as "Infinity".
    model_config = ConfigDict(frozen=True, extra="forbid", ser_json_inf_nan="strings")

    op: str
    kind: OpKind
    n: int
    measured_max_rel: float
    margin_rel: float
    bug_effect_min_rel: float
    bug_ratio: float
    noise_ratio: float
    outcome: OpOutcome


@dataclass(frozen=True)
class MarginPolicy:
    """Every constant the margins use. The report prints it and tests vary it."""

    alpha: float = 0.01
    unit_roundoff: float = 2.0**-24
    adamw_flops_k: int = 10
    exp_log_ulp: float = 2.0
    arbiter_factor: float = 2.0
    # S4 floors, in fp32 ulps of the tensor's scale. Measured on correct eager_gpu code against the
    # CPU reference, 8 seeds x steps 1, 2, 10, 100 (worst case): loss 0.42, logits 5.9, grad 19,
    # param 66; each constant is the worst case rounded up to the next power of two or more.
    arbiter_k_loss: float = 2.0
    arbiter_k_logits: float = 16.0
    arbiter_k_grad: float = 64.0
    arbiter_k_param: float = 256.0
    # A gradient at most this many ulps of the largest gradient is rounding noise. Adam turns such
    # noise into a full lr-sized step, so two correct lanes differ by up to factor * lr there.
    arbiter_noise_grad_ulps: float = 8.0
    arbiter_adam_lr_factor: float = 2.0
    # A ReLU pre-activation within this many ulps of the largest one may flip its gate in a lane.
    arbiter_kink_ulps: float = 64.0
    # A lane that flips a gate lands on the allowance itself, so it takes a margin over it.
    arbiter_flip_factor: float = 2.0
    min_bug_ratio: float = 10.0
    min_noise_ratio: float = 2.0
    max_noise_ratio: float = 1000.0

    def __post_init__(self) -> None:
        """Reject an alpha outside (0, 1)."""
        if not 0.0 < self.alpha < 1.0:
            raise MarginInputError(f"alpha must be in (0, 1), got {self.alpha}")

    def lam(self, n: int, m_elements: int) -> float:
        """Return lambda = sqrt(2 ln(4 n M / alpha)) for reduction length n over M elements."""
        return math.sqrt(2.0 * math.log(4.0 * n * m_elements / self.alpha))

    def gamma(self, n: int) -> float:
        """Return the deterministic constant n u / (1 - n u)."""
        nu = n * self.unit_roundoff
        if nu >= 1.0:
            raise MarginInputError(f"n u = {nu} >= 1: the bound is vacuous for n = {n}")
        return nu / (1.0 - nu)

    def margin(self, kind: OpKind, n: int, m_elements: int, scale: _F64) -> Margin:
        """Return the margin for ``kind``, element-wise over ``scale``.

        ``scale`` is ``|X||Y|`` for an inner product and ``max|p|`` for AdamW. Softmax kinds need
        a second operand and go through ``softmax_margin``.

        Raises:
            MarginInputError: if ``scale`` holds a non-finite value, n, M are not positive, or
                ``kind`` is a softmax kind.
        """
        if kind in _SOFTMAX_KINDS:
            raise MarginInputError(f"{kind.value} margins come from softmax_margin")
        if n < 1 or m_elements < 1:
            raise MarginInputError(f"n and M must be positive, got n={n}, M={m_elements}")
        _require_finite(scale)
        u = self.unit_roundoff
        lam = self.lam(n, m_elements)
        if kind is OpKind.INNER_PRODUCT:
            prob = np.minimum(2.0 * lam * math.sqrt(n) * u, 2.0 * self.gamma(n)) * scale
            return Margin(kind, n, lam, prob, 2.0 * self.gamma(n) * scale)
        if kind is OpKind.ADAMW:
            # One fixed-k flop bound, no probabilistic form: both fields are the same array, so
            # ASSUMPTION_VIOLATED cannot arise here. ``scale`` is max|p| over the tensor, so the
            # bound is loose for small |p| (the update is not bounded by |p|; looser = fewer kills).
            bound = 2.0 * self.adamw_flops_k * u * scale
            return Margin(kind, n, lam, bound, bound)
        zeros = np.zeros_like(scale)
        return Margin(kind, n, lam, zeros, zeros)

    def softmax_c_f(self, n: int) -> float:
        """The softmax rounding constant over ``n`` scores; one ulp is up to 2u."""
        return 2.0 * self.exp_log_ulp + n + 2.0

    def softmax_margin(
        self, kind: OpKind, n: int, propagated: _F64, magnitude: _F64, shift: _F64
    ) -> Margin:
        """Return the ADR-0002 point 3 margin of a softmax or log-softmax over ``n`` scores.

        ``propagated`` is ``p_i(|dz_i| + sum p_j|dz_j|)`` for a softmax and
        ``|dz_i| + sum p_j|dz_j|`` for a log-softmax. ``magnitude`` sets the rounding term: ``p_i``
        for a softmax, whose rounding error is relative to the probability, and
        ``|z_i| + |logsumexp z|`` for a log-softmax, whose error is absolute plus the rounding of
        the subtraction. ``shift`` is ``|d_i| + sum p_j|d_j|`` with ``d = z - max z``: rounding
        that subtraction moves ``exp(d)`` by a relative ``u|d|``, in the numerator and in the sum.
        The rounding term counts twice, once per fp32 side of the comparison.
        The bound is deterministic, so it carries no λ.

        Raises:
            MarginInputError: if ``kind`` is not a softmax kind, n is not positive, or an operand
                is non-finite.
        """
        if kind not in _SOFTMAX_KINDS:
            raise MarginInputError(f"softmax_margin needs a softmax kind, got {kind.value}")
        if n < 1:
            raise MarginInputError(f"n must be positive, got n={n}")
        _require_finite(propagated)
        _require_finite(magnitude)
        _require_finite(shift)
        u = self.unit_roundoff
        c_f_u = self.softmax_c_f(n) * u
        if kind is OpKind.SOFTMAX:
            bound = propagated + 2.0 * (c_f_u + u * shift) * magnitude
        else:
            bound = propagated + 2.0 * (c_f_u + u * (magnitude + shift))
        return Margin(kind, n, 0.0, bound, bound)

    def grade(
        self, *, op: str, margin: Margin, measured_max: float, bug_effect_min: float
    ) -> OpCheck:
        """Grade one op against its margin; all values share one unit (relative to the scale)."""
        margin_max = float(margin.probabilistic.max())
        bug_ratio = bug_effect_min / margin_max if margin_max > 0 else math.inf
        noise_ratio = margin_max / measured_max if measured_max > 0 else math.inf
        outcome = self._outcome(margin, measured_max, bug_ratio, noise_ratio)
        return OpCheck(
            op=op,
            kind=margin.kind,
            n=margin.n,
            measured_max_rel=measured_max,
            margin_rel=margin_max,
            bug_effect_min_rel=bug_effect_min,
            bug_ratio=bug_ratio,
            noise_ratio=noise_ratio,
            outcome=outcome,
        )

    def _outcome(
        self, margin: Margin, measured_max: float, bug_ratio: float, noise_ratio: float
    ) -> OpOutcome:
        """Exceeded, assumption violated, too tight, vacuous or within, in that order."""
        if margin.kind is OpKind.EXACT:
            return OpOutcome.WITHIN if measured_max == 0 else OpOutcome.EXCEEDED
        if not math.isfinite(measured_max) or measured_max > float(margin.deterministic.max()):
            return OpOutcome.EXCEEDED
        if measured_max > float(margin.probabilistic.max()):
            return OpOutcome.ASSUMPTION_VIOLATED
        if noise_ratio < self.min_noise_ratio:
            return OpOutcome.TOO_TIGHT
        # zero error gives noise_ratio inf: a self-comparison, not a test of the margin
        if bug_ratio < self.min_bug_ratio or noise_ratio > self.max_noise_ratio:
            return OpOutcome.VACUOUS
        return OpOutcome.WITHIN
