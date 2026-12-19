"""A plain read of one training run: how many seeds reached each phase, and at which median step."""

import numpy as np

from cgeval.core.phase_fsm import Phase
from cgeval.core.ports import RunResult

__all__ = ["READ_PHASES", "read_phases"]

READ_PHASES: tuple[Phase, ...] = (Phase.MEMORIZED, Phase.GROKKED)


def read_phases(label: str, run: RunResult) -> tuple[str, dict[str, float]]:
    """``"<label>: 4 of 4 seeds memorized (median step 680), ..."`` and the medians by name.

    A seed that never reached a phase is counted in the total, not dropped from it.
    """
    parts: list[str] = []
    medians: dict[str, float] = {}
    for phase in READ_PHASES:
        steps = run.phases[:, phase]
        reached = steps[steps >= 0]
        name = phase.name.lower()
        text = f"{reached.size} of {steps.size} seeds {name}"
        if reached.size:
            medians[f"median_{name}_step"] = float(np.median(reached))
            text += f" (median step {int(medians[f'median_{name}_step'])})"
        parts.append(text)
    return f"{label}: " + ", ".join(parts), medians
