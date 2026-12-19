"""The per-step fp64 arbiter (ADR-0002 point 6), graded per element.

Each element must satisfy err(fast)_i <= factor * max_j err(eager)_j + floor_i. The eager error
is the tensor's largest: one element's eager error is a single draw of rounding noise, and
correct GPU code failed a per-element comparison at step 1000 although its largest error (4.0e-9)
was close to the CPU's (3.1e-9). The floor is k fp32 ulps of the scale the tensor was computed at
(``arbiter_floor``), measured on correct code. A floor sized to each element's own value failed
correct GPU code by 1e9, because an fp32 result is off by the rounding of its operands, not of
itself. A fault below the tensor's noise level cannot be seen by an fp32 comparison; a larger one
fails. ``worst_ratio`` is the largest err(fast)_i over its bound; the tensor passes at 1 or less.
"""

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from cgeval.core.errors import MarginInputError
from cgeval.core.numerics.margins import MarginPolicy

__all__ = ["ArbiterCheck", "fp64_arbiter", "pair_arbiter"]


class ArbiterCheck(BaseModel):
    """One arbiter row: the two errors against the fp64 reference, the slack and the verdict."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    step: int
    seed: int
    tensor: str
    err_fast: float
    err_eager: float
    slack_ulp32: float
    worst_ratio: float
    passed: bool


def _abs_err(x: NDArray[np.float32], ref64: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.abs(x.astype(np.float64) - ref64)


def fp64_arbiter(
    *,
    where: tuple[int, int, str],
    fast: NDArray[np.float32],
    eager: NDArray[np.float32],
    ref64: NDArray[np.float64],
    floor: NDArray[np.float64],
) -> ArbiterCheck:
    """Grade one tensor of one step against the fp64 reference.

    Args:
        where: ``(step, seed, tensor_name)`` recorded in the result.
        fast: the backend under test, fp32.
        eager: the eager reference backend, fp32.
        ref64: the same step computed in fp64 from the same pre-step state.
        floor: the positive absolute slack per element (``arbiter_floor.step_floors``).

    Raises:
        MarginInputError: on a shape mismatch, a non-finite value or a non-positive floor.
    """
    if not (fast.shape == eager.shape == ref64.shape):
        raise MarginInputError(f"shape mismatch: {fast.shape}, {eager.shape}, {ref64.shape}")
    if fast.size == 0:
        raise MarginInputError(f"empty tensor {where[2]}: nothing to grade")
    if not all(np.isfinite(a).all() for a in (fast, eager, ref64)):
        raise MarginInputError(f"non-finite value in the arbiter inputs for {where[2]}")
    err_fast, err_eager = _abs_err(fast, ref64), _abs_err(eager, ref64)
    return _check(where, (err_fast, err_eager), floor, ref64, noise_sum=float(err_eager.max()))


def pair_arbiter(
    *,
    where: tuple[int, int, str],
    lanes: tuple[NDArray[np.float32], NDArray[np.float32]],
    eager: NDArray[np.float32],
    ref64: NDArray[np.float64],
    floor: NDArray[np.float64],
) -> ArbiterCheck:
    """Grade two lanes against each other, implementation to implementation.

    The trusted rounding noise is the eager reference's largest error against fp64, never a
    tested lane's own (a faulty lane would widen its own bound). Each correct lane is within
    factor * noise + floor of fp64, so two of them differ by at most twice that: element i must
    satisfy |a_i - b_i| <= 2 * factor * noise + 2 * floor_i. ``err_fast`` of the result is the
    largest pair difference and ``err_eager`` the 2 x noise it is judged against.

    Raises:
        MarginInputError: on a shape mismatch, a non-finite value or a non-positive floor.
    """
    lane_a, lane_b = lanes
    if not (lane_a.shape == lane_b.shape == ref64.shape):
        raise MarginInputError(f"shape mismatch: {lane_a.shape}, {lane_b.shape}, {ref64.shape}")
    if lane_a.size == 0:
        raise MarginInputError(f"empty tensor {where[2]}: nothing to grade")
    if not all(np.isfinite(a).all() for a in (lane_a, lane_b, ref64)):
        raise MarginInputError(f"non-finite value in the pair inputs for {where[2]}")
    if eager.shape != ref64.shape or not np.isfinite(eager).all():
        raise MarginInputError(f"bad eager reference for {where[2]}")
    noise = 2.0 * float(_abs_err(eager, ref64).max())  # two correct lanes: 2x the allowed error
    diff = np.abs(lane_a.astype(np.float64) - lane_b.astype(np.float64))
    return _check(where, (diff, np.full_like(diff, noise)), 2.0 * floor, ref64, noise_sum=noise)


def _check(
    where: tuple[int, int, str],
    errs: tuple[NDArray[np.float64], NDArray[np.float64]],
    floor: NDArray[np.float64],
    ref64: NDArray[np.float64],
    *,
    noise_sum: float,
) -> ArbiterCheck:
    err_fast, err_eager = errs
    if floor.shape != ref64.shape or not (floor > 0.0).all():
        raise MarginInputError(f"the floor for {where[2]} must be positive, one per element")
    # noise_sum is the tensor's rounding noise, not one element's sample of it
    factor = MarginPolicy().arbiter_factor  # read per call, not frozen at import
    worst_ratio = float(np.max(err_fast / (factor * noise_sum + floor)))
    return ArbiterCheck(
        step=where[0],
        seed=where[1],
        tensor=where[2],
        err_fast=float(err_fast.max()),
        err_eager=float(err_eager.max()),
        slack_ulp32=float(np.spacing(np.float32(np.max(np.abs(ref64))))),
        worst_ratio=worst_ratio,
        passed=worst_ratio <= 1.0,
    )
