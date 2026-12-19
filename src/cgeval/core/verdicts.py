"""Stages, verdicts and the one rule that decides whether a stage runs for a backend lane."""

import math
from collections.abc import Sequence
from enum import Enum, IntEnum, auto

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cgeval.core.ports import BackendName, Role

__all__ = [
    "GLOBAL_STAGES",
    "STAGES_BY_ROLE",
    "BitCheck",
    "LaneAction",
    "ParityCell",
    "Stage",
    "StageVerdict",
    "Verdict",
    "lane_rule",
]


class Stage(IntEnum):
    """The eval train, ordered by value; cheap stages gate expensive ones.

    5 to 7 are unused: a person reads training runs (ADR-0021), and ``cgeval bench`` measures speed.
    """

    S0_PREFLIGHT = 0
    S1_AA_CALIBRATE = 1
    S2_PER_OP = 2
    S3_BIT_EXACT = 3
    S4_ONE_STEP_FP64 = 4
    S8_REPORT = 8


class Verdict(Enum):
    """The outcome of one stage for one lane."""

    # auto() gives each member its name in lower case, the value stored in results.json.
    @staticmethod
    def _generate_next_value_(name: str, start: int, count: int, last_values: list[str]) -> str:
        return name.lower()

    PASS = auto()
    FAIL = auto()
    SKIPPED_UPSTREAM_RED = auto()
    NOT_APPLICABLE = auto()

    @property
    def keeps_lane_open(self) -> bool:
        """True when later stages of the lane may still run."""
        return self in (Verdict.PASS, Verdict.NOT_APPLICABLE)


class LaneAction(Enum):
    """What the train does with a stage for a backend."""

    RUN = "run"
    SKIP_UPSTREAM_RED = "skip_upstream_red"
    NOT_APPLICABLE = "not_applicable"


class BitCheck(BaseModel):
    """An owed pair's worst ULP distance per part; zero everywhere means bit-identical."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metrics_max_ulp: int = Field(ge=0)
    weights_max_ulp: int = Field(ge=0)
    optimizer_max_ulp: int = Field(ge=0)
    first_difference: str | None  # "step N in seed S <tensor>", None when bit-identical

    @property
    def max_ulp(self) -> int:
        """The worst distance over metrics, final weights and AdamW moments."""
        return max(self.metrics_max_ulp, self.weights_max_ulp, self.optimizer_max_ulp)


class ParityCell(BaseModel):
    """One cell of the bit-parity matrix (FR-9).

    ``against == trainer`` is the trainer's own rerun. ``check`` is None when the two trainers
    have different arithmetic keys and owe no parity; an own rerun always owes it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    trainer: BackendName
    against: BackendName
    check: BitCheck | None

    @model_validator(mode="after")
    def _rerun_owes_parity(self) -> "ParityCell":
        if self.check is None and self.is_rerun:
            raise ValueError(f"{self.trainer.value} owes bit parity with its own rerun")
        return self

    @property
    def is_rerun(self) -> bool:
        """True when the cell compares a trainer with its own second run."""
        return self.against is self.trainer


class StageVerdict(BaseModel):
    """One row of the stage x backend table; ``backend`` is None for a global stage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stage: Stage
    backend: BackendName | None
    verdict: Verdict
    measured: dict[str, float]
    thresholds: dict[str, float]
    reason: str
    duration_s: float
    parity_cells: tuple[ParityCell, ...] = ()  # S3 only: the lane's row of the bit-parity matrix

    @field_validator("measured", "thresholds")
    @classmethod
    def _require_finite(cls, values: dict[str, float]) -> dict[str, float]:
        bad = sorted(name for name, value in values.items() if not math.isfinite(value))
        if bad:
            raise ValueError(f"non-finite values for {bad}")
        return values


GLOBAL_STAGES: frozenset[Stage] = frozenset(
    {Stage.S0_PREFLIGHT, Stage.S1_AA_CALIBRATE, Stage.S8_REPORT}
)

_LANE_FULL = frozenset(s for s in Stage if s not in GLOBAL_STAGES)
# A comparator is graded one step against fp64; a TF32 arm is not certified at all.
_LANE_COMPARE = frozenset({Stage.S4_ONE_STEP_FP64})

STAGES_BY_ROLE: dict[Role, frozenset[Stage]] = {
    Role.REFERENCE: _LANE_FULL,
    Role.UNDER_TEST: _LANE_FULL,
    Role.COMPARATOR: _LANE_COMPARE,
    Role.CHARACTERISED: frozenset(),
}


def lane_rule(
    stage: Stage,
    role: Role,
    own: Sequence[StageVerdict],
    reference: Sequence[StageVerdict],
) -> LaneAction:
    """Decide RUN, SKIP_UPSTREAM_RED or NOT_APPLICABLE for ``stage`` in one backend lane.

    A global stage always runs. A lane stage the role does not use is not applicable. Otherwise a
    stage is skipped when the lane's own earlier stage, or (for another role) the reference lane,
    did not keep the lane open.
    """
    if stage in GLOBAL_STAGES:
        return LaneAction.RUN
    if stage not in STAGES_BY_ROLE[role]:
        return LaneAction.NOT_APPLICABLE
    upstream = list(own) if role is Role.REFERENCE else [*own, *reference]
    if any(v.stage < stage and not v.verdict.keeps_lane_open for v in upstream):
        return LaneAction.SKIP_UPSTREAM_RED
    return LaneAction.RUN
