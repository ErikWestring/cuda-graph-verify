"""build_results: assemble ``ResultsV2`` from the run record."""

from cgeval.app.record import ArtefactKey, RunRecord
from cgeval.core.calibration import Calibration
from cgeval.core.env_rules import EnvRecord
from cgeval.core.numerics.op_checks import OpChecks
from cgeval.core.results_schema import ResultsV2
from cgeval.core.spec import RunSpec

__all__ = ["build_results"]


def _op_checks_per_device(record: RunRecord) -> tuple[OpChecks, ...]:
    """One entry per device: S2 grades the device, so every lane on it carries the same rows."""
    by_device: dict[str, OpChecks] = {}
    for checks in record.lane_artefacts(ArtefactKey.OP_CHECKS, OpChecks).values():
        _ = by_device.setdefault(checks.device, checks)
    return tuple(by_device.values())


def build_results(spec: RunSpec, record: RunRecord) -> ResultsV2:
    """Collect every published artefact (absent ones stay None or empty) and all verdicts."""
    has = record.has
    return ResultsV2(
        spec_digest=spec.digest(),
        env=record.get(ArtefactKey.ENV, EnvRecord) if has(ArtefactKey.ENV) else None,
        calibration=(
            record.get(ArtefactKey.CALIBRATION, Calibration)
            if has(ArtefactKey.CALIBRATION)
            else None
        ),
        op_checks=_op_checks_per_device(record),
        verdicts=record.verdicts,
    )
