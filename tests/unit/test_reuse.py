import json
from pathlib import Path

import pytest

from cgeval.app.record import ArtefactKey, RunRecord
from cgeval.app.reuse import load_prior, restore_artefacts
from cgeval.core.errors import CgevalError
from cgeval.core.numerics.op_checks import OpChecks
from cgeval.core.ports import BackendName
from cgeval.core.verdicts import Stage, Verdict

_ROW: dict[str, object] = {"measured": {}, "thresholds": {}, "reason": "r", "duration_s": 0.0}


def _verdict(stage: int, backend: str | None, verdict: str) -> dict[str, object]:
    return {**_ROW, "stage": stage, "backend": backend, "verdict": verdict}


def _write(tmp_path: Path, verdicts: list[dict[str, object]]) -> Path:
    raw: dict[str, object] = {
        "verdicts": verdicts,
        "op_checks": [{"device": "cpu", "checks": []}],
        "calibration": None,
        "a_key_the_schema_dropped": 1,
    }
    path = tmp_path / "results.json"
    path.write_text(json.dumps(raw))
    return path


def test_only_passed_s1_to_s4_verdicts_are_kept(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        [
            _verdict(0, None, "pass"),
            _verdict(2, "cpu", "pass"),
            _verdict(3, "cpu", "fail"),
            _verdict(4, "cudagraph", "not_applicable"),
            _verdict(6, "vectorized", "fail"),
            _verdict(7, "cpu", "pass"),
            _verdict(8, None, "pass"),
        ],
    )
    kept = load_prior(path).verdicts
    assert set(kept) == {
        (Stage.S2_PER_OP, BackendName.CPU),
        (Stage.S4_ONE_STEP_FP64, BackendName.CUDAGRAPH),
    }
    assert kept[(Stage.S2_PER_OP, BackendName.CPU)].verdict is Verdict.PASS


def test_a_missing_prior_file_is_a_loud_error(tmp_path: Path) -> None:
    with pytest.raises(CgevalError):
        load_prior(tmp_path / "absent.json")


def test_op_checks_come_back_for_a_reused_s2_lane(tmp_path: Path) -> None:
    prior = load_prior(_write(tmp_path, [_verdict(2, "cpu", "pass")]))
    record = RunRecord()
    restore_artefacts(prior, record, {BackendName.CPU: "cpu", BackendName.EAGER_GPU: "cuda"})
    assert set(record.lane_artefacts(ArtefactKey.OP_CHECKS, OpChecks)) == {BackendName.CPU}
