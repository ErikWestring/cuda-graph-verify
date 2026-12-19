"""Reuse of what a prior run already passed: a rerun computes only the failed or missing pieces.

A (stage, lane) verdict is reusable when it is PASS or NOT_APPLICABLE. S0 (the environment of THIS
run) and S8 (the report) are never reused. The artefacts the report
needs from a reused stage (S1 calibration, S2 op checks) are restored from the prior results.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from pydantic import TypeAdapter

from cgeval.app.record import ArtefactKey, RunRecord
from cgeval.core.calibration import Calibration
from cgeval.core.errors import CgevalError
from cgeval.core.numerics.op_checks import OpChecks
from cgeval.core.ports import BackendName
from cgeval.core.verdicts import Stage, StageVerdict, Verdict

__all__ = ["PriorRun", "load_prior", "restore_artefacts"]

_REUSABLE_STAGES = frozenset(
    {
        Stage.S1_AA_CALIBRATE,
        Stage.S2_PER_OP,
        Stage.S3_BIT_EXACT,
        Stage.S4_ONE_STEP_FP64,
    }
)
_REUSABLE_VERDICTS = frozenset({Verdict.PASS.value, Verdict.NOT_APPLICABLE.value})
_VERDICTS = TypeAdapter(StageVerdict)
_OP_CHECKS = TypeAdapter(tuple[OpChecks, ...])


@dataclass(frozen=True)
class PriorRun:
    """The passed verdicts of an earlier run and the artefacts they published."""

    verdicts: dict[tuple[Stage, BackendName | None], StageVerdict] = field(
        default_factory=dict[tuple[Stage, BackendName | None], StageVerdict]
    )
    op_checks: tuple[OpChecks, ...] = ()
    calibration: Calibration | None = None


def restore_artefacts(
    prior: PriorRun, record: RunRecord, lane_device: Mapping[BackendName, str]
) -> None:
    """Put back what the reused stages published: S1's calibration, S2's op rows per lane."""
    if prior.calibration is not None and (Stage.S1_AA_CALIBRATE, None) in prior.verdicts:
        record.put(ArtefactKey.CALIBRATION, prior.calibration)
    by_device = {c.device: c for c in prior.op_checks}
    for lane, device in lane_device.items():
        if (Stage.S2_PER_OP, lane) in prior.verdicts and device in by_device:
            record.put_lane(ArtefactKey.OP_CHECKS, lane, by_device[device])


def load_prior(results_json: Path) -> PriorRun:
    """Read ``results_json`` leniently: keys the current schema dropped are ignored."""
    if not results_json.is_file():
        raise CgevalError(f"{results_json}: no prior results to reuse")
    raw = cast(dict[str, Any], json.loads(results_json.read_text()))
    kept: dict[tuple[Stage, BackendName | None], StageVerdict] = {}
    for item in cast(list[dict[str, Any]], raw["verdicts"]):
        if item["verdict"] not in _REUSABLE_VERDICTS:
            continue
        if item["stage"] not in _REUSABLE_STAGES:
            continue
        verdict = _VERDICTS.validate_python(item)
        kept[(verdict.stage, verdict.backend)] = verdict
    calibration = raw.get("calibration")
    return PriorRun(
        verdicts=kept,
        op_checks=_OP_CHECKS.validate_python(raw["op_checks"]),
        calibration=None if calibration is None else Calibration.model_validate(calibration),
    )
