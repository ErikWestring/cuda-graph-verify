"""S2: does each op agree with the oracle within its derived margin?

This stage checks the DEVICE's arithmetic, not a lane's code. The
op-isolated harness compares plain PyTorch ops with ``core.fastmath`` on the lane's device; no
backend runs. So every lane on one device gets the same verdict, and a fault inside a lane (a wrong
beta2, a mask off by one) is localised by S3 and S4, which run the lane's own ``train`` and
``step_from``. Every lane publishes its rows; the results keep one entry per device.
"""

import time
from collections.abc import Sequence

from cgeval.app.eval_train import TrainContext
from cgeval.app.record import ArtefactKey
from cgeval.core.numerics.margins import MarginPolicy, OpOutcome
from cgeval.core.numerics.op_checks import OpChecks
from cgeval.core.numerics.op_harness import run_op_checks
from cgeval.core.ports import BackendName
from cgeval.core.verdicts import Stage, StageVerdict, Verdict

__all__ = ["run_s2"]


def _reason(checks: OpChecks) -> str:
    bad = [f"{c.op}: {c.outcome.value}" for c in checks.checks if c.outcome is not OpOutcome.WITHIN]
    if bad:
        return "; ".join(bad)
    n_ops = len(checks.checks)
    return f"{n_ops} device ops within margin on {checks.device} (trainer code is S3-S4)"


def _margin_ratio(measured_max_rel: float, margin_rel: float, op: str) -> float:
    """Measured error over its derived margin; a margin of zero or less is a bug upstream."""
    if margin_rel <= 0.0:
        raise ValueError(f"op {op}: derived margin must be positive, got {margin_rel}")
    return measured_max_rel / margin_rel


def run_s2(ctx: TrainContext, lanes: Sequence[BackendName]) -> list[StageVerdict]:
    """Grade the op cases on the device of the lane; one verdict for the lane."""
    (lane,) = lanes
    started = time.monotonic()
    device = ctx.backends[lane].capabilities().arithmetic.device.value
    checks = run_op_checks(ctx.spec.model, ctx.spec.optim, MarginPolicy(), device)
    ctx.record.put_lane(ArtefactKey.OP_CHECKS, lane, checks)
    worst = max(_margin_ratio(c.measured_max_rel, c.margin_rel, c.op) for c in checks.checks)
    return [
        StageVerdict(
            stage=Stage.S2_PER_OP,
            backend=lane,
            verdict=Verdict.PASS if checks.all_within else Verdict.FAIL,
            measured={"worst_measured_over_margin": worst},
            thresholds={"worst_measured_over_margin": 1.0},
            reason=_reason(checks),
            duration_s=time.monotonic() - started,
        )
    ]
