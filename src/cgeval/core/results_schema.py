"""ResultsV2, the versioned file contract of one run (``results.json``)."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from cgeval.core.calibration import Calibration
from cgeval.core.env_rules import EnvRecord
from cgeval.core.numerics.op_checks import OpChecks
from cgeval.core.verdicts import StageVerdict, Verdict

__all__ = ["ResultsV2"]


class ResultsV2(BaseModel):
    """Everything a reader needs: verdicts, calibration, op checks.

    ``op_checks`` holds one entry per device.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["2"] = "2"
    spec_digest: str
    env: EnvRecord | None
    calibration: Calibration | None
    op_checks: tuple[OpChecks, ...]
    verdicts: tuple[StageVerdict, ...]

    @property
    def red_lanes(self) -> tuple[str, ...]:
        """Names of the backends with a FAIL verdict, in first-seen order."""
        names = [v.backend.value for v in self.verdicts if v.backend and v.verdict is Verdict.FAIL]
        return tuple(dict.fromkeys(names))

    @property
    def is_green(self) -> bool:
        """True when no verdict is FAIL."""
        return not any(v.verdict is Verdict.FAIL for v in self.verdicts)
