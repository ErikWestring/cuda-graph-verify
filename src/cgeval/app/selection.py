"""Which stages and lanes a ``certify`` run covers: ``--stage`` and ``--lane``."""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from cgeval.app.eval_train import StageFn
from cgeval.core.errors import UsageError
from cgeval.core.ports import BackendName
from cgeval.core.verdicts import Stage

__all__ = ["Selection", "parse_stages", "select_lanes", "select_stages"]


@dataclass(frozen=True)
class Selection:
    """Empty ``stages`` or ``lanes`` means everything the mode runs."""

    stages: tuple[Stage, ...] = ()
    lanes: tuple[BackendName, ...] = ()


def parse_stages(texts: Sequence[str]) -> tuple[Stage, ...]:
    """Turn ``S3`` or ``S3_BIT_EXACT`` (any case) into stages; an unknown one is a usage error."""
    out: list[Stage] = []
    for text in texts:
        head = re.match(r"S(\d+)", text.strip().upper())
        matches = [s for s in Stage if head and s.name.startswith(f"S{head.group(1)}_")]
        if not matches:
            valid = ", ".join(f"S{s.value}" for s in Stage)
            raise UsageError(f"unknown stage {text!r}; use one of {valid}")
        out.append(matches[0])
    return tuple(dict.fromkeys(sorted(out)))


def select_stages(
    mode_stages: Sequence[tuple[Stage, StageFn]], wanted: tuple[Stage, ...]
) -> tuple[tuple[Stage, StageFn], ...]:
    """Keep the wanted stages of this mode, plus the report (S8) which always runs."""
    if not wanted:
        return tuple(mode_stages)
    offered = {s for s, _ in mode_stages}
    absent = [s for s in wanted if s not in offered]
    if absent:
        names = ", ".join(f"S{s.value}" for s in absent)
        have = ", ".join(f"S{s.value}" for s in sorted(offered - {Stage.S8_REPORT}))
        raise UsageError(f"{names} is not part of this certify mode (it runs {have})")
    keep = {*wanted, Stage.S8_REPORT}
    return tuple((s, fn) for s, fn in mode_stages if s in keep)


def select_lanes(
    default: Sequence[BackendName],
    wanted: tuple[BackendName, ...],
    references: Sequence[BackendName],
) -> tuple[BackendName, ...]:
    """The wanted lanes after the reference lanes every stage grades against."""
    if not wanted:
        return tuple(default)
    return tuple(dict.fromkeys([*references, *wanted]))
