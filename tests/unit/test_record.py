import pytest
from pydantic import BaseModel

from cgeval.app.record import ArtefactKey, RecordError, RunRecord
from cgeval.core.ports import BackendName
from cgeval.core.verdicts import Stage, StageVerdict, Verdict


class _Art(BaseModel):
    x: int


def _verdict(stage: Stage, backend: BackendName | None) -> StageVerdict:
    return StageVerdict(
        stage=stage,
        backend=backend,
        verdict=Verdict.PASS,
        measured={},
        thresholds={},
        reason="ok",
        duration_s=0.1,
    )


def test_verdicts_are_kept_in_order_and_filtered_by_backend_and_stage() -> None:
    rec = RunRecord()
    first = _verdict(Stage.S0_PREFLIGHT, None)
    second = _verdict(Stage.S3_BIT_EXACT, BackendName.CUDAGRAPH)
    rec.add(first)
    rec.add(second)
    assert rec.verdicts == (first, second)
    assert rec.verdicts_for(BackendName.CUDAGRAPH) == (second,)
    assert rec.verdicts_for(BackendName.CUDAGRAPH, Stage.S0_PREFLIGHT) == ()
    assert rec.verdicts_for(None) == (first,)


def test_an_artefact_cannot_be_replaced_or_read_early_or_as_the_wrong_type() -> None:
    rec = RunRecord()
    with pytest.raises(RecordError, match="not been recorded"):
        rec.get(ArtefactKey.ENV, _Art)
    rec.put(ArtefactKey.ENV, _Art(x=1))
    with pytest.raises(RecordError, match="already recorded"):
        rec.put(ArtefactKey.ENV, _Art(x=2))
    assert rec.get(ArtefactKey.ENV, _Art).x == 1 and rec.has(ArtefactKey.ENV)

    class _Other(BaseModel):
        y: int

    with pytest.raises(RecordError, match="not _Other"):
        rec.get(ArtefactKey.ENV, _Other)


def test_a_lane_artefact_cannot_be_stored_twice_for_one_lane_but_two_lanes_coexist() -> None:
    rec = RunRecord()
    rec.put_lane(ArtefactKey.ENV, BackendName.CUDAGRAPH, _Art(x=1))
    rec.put_lane(ArtefactKey.ENV, BackendName.CPU, _Art(x=2))
    with pytest.raises(RecordError, match="already recorded"):
        rec.put_lane(ArtefactKey.ENV, BackendName.CUDAGRAPH, _Art(x=3))
    found = rec.lane_artefacts(ArtefactKey.ENV, _Art)
    assert {b: a.x for b, a in found.items()} == {BackendName.CUDAGRAPH: 1, BackendName.CPU: 2}


def test_lane_artefacts_read_as_the_wrong_type_are_refused() -> None:
    rec = RunRecord()
    rec.put_lane(ArtefactKey.ENV, BackendName.CPU, _Art(x=1))

    class _Other(BaseModel):
        y: int

    with pytest.raises(RecordError, match="not _Other"):
        _ = rec.lane_artefacts(ArtefactKey.ENV, _Other)
