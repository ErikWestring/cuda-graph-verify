"""OpChecks: the per-op grading rows one device publishes (the S2 artefact)."""

from pydantic import BaseModel, ConfigDict

from cgeval.core.numerics.margins import OpCheck, OpOutcome

__all__ = ["OpChecks"]


class OpChecks(BaseModel):
    """Every op row of one device; the artefact S2 publishes for the report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    device: str
    checks: tuple[OpCheck, ...]

    @property
    def all_within(self) -> bool:
        """True when no op is exceeded, too tight, vacuous or assumption-violated."""
        return all(c.outcome is OpOutcome.WITHIN for c in self.checks)
