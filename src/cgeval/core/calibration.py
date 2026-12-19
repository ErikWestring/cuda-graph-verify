"""What S1 learns before any backend is graded.

Is the oracle repeatable, and how far apart do two correct implementations land on the phase
onsets.
"""

from pydantic import BaseModel, ConfigDict

from cgeval.core.stats.agreement import LimitsOfAgreement

__all__ = ["Calibration"]


class Calibration(BaseModel):
    """The CPU rerun result and the short A/A onset agreement (None when no GPU reference ran)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cpu_rerun_max_ulp: int
    aa_onset_loa: LimitsOfAgreement | None
    n_probe_seeds: int
    n_onset_pairs: int
