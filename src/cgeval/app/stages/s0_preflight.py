"""S0: capture the environment and check it is fit to measure in.

One global verdict. The captured ``EnvRecord`` is stored for the report whether or not it passes.
"""

import time
from collections.abc import Callable, Sequence

from cgeval.adapters.env import capture_env
from cgeval.app.eval_train import TrainContext
from cgeval.app.record import ArtefactKey
from cgeval.core.env_rules import (
    FIX_TEXT,
    EnvRecord,
    PreflightCheck,
    PreflightProblem,
    preflight_problems,
)
from cgeval.core.ports import BackendName
from cgeval.core.verdicts import Stage, StageVerdict, Verdict

__all__ = ["run_s0"]


def _reason(problems: Sequence[PreflightProblem], waived: frozenset[PreflightCheck]) -> str:
    text = (
        "; ".join(
            f"{p.check.value}: expected {p.expected}, found {p.found} (fix: {FIX_TEXT[p.check]})"
            for p in problems
        )
        or "the environment matches the pin"
    )
    if not waived:
        return text
    return f"{text} (waived by the caller: {', '.join(sorted(c.value for c in waived))})"


def run_s0(
    ctx: TrainContext,
    lanes: Sequence[BackendName],
    capture: Callable[[bool], EnvRecord] = capture_env,
) -> list[StageVerdict]:
    """Capture the environment, publish it, and fail with every violated condition named.

    ``lanes`` is empty for a global stage; ``capture`` is injectable so S0 is testable on CPU.
    """
    started = time.monotonic()
    env = capture(ctx.clocks_locked)
    ctx.record.put(ArtefactKey.ENV, env)
    problems = preflight_problems(env, ctx.env_pin)
    return [
        StageVerdict(
            stage=Stage.S0_PREFLIGHT,
            backend=None,
            verdict=Verdict.FAIL if problems else Verdict.PASS,
            measured={"problems": float(len(problems))},
            thresholds={"problems": 0.0},
            reason=_reason(problems, ctx.env_pin.waived),
            duration_s=time.monotonic() - started,
        )
    ]
