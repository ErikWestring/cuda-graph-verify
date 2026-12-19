"""File-boundary models reject bad input and unknown keys; good input is accepted unchanged."""

import math

import pytest
from pydantic import BaseModel, ValidationError

from cgeval.core.numerics.arbiter import ArbiterCheck
from cgeval.core.numerics.margins import OpCheck, OpKind, OpOutcome
from cgeval.core.numerics.ulp import FirstDifference, UlpHistogram
from cgeval.core.stats.intervals import Estimate, Interval, IntervalMethod
from cgeval.core.verdicts import Stage, StageVerdict, Verdict


def _interval(lo: float = 0.0, hi: float = 1.0, level: float = 0.95) -> Interval:
    return Interval(lo=lo, hi=hi, level=level, method=IntervalMethod.T)


def _verdict(**overrides: object) -> StageVerdict:
    fields: dict[str, object] = {
        "stage": Stage.S2_PER_OP,
        "backend": None,
        "verdict": Verdict.PASS,
        "measured": {"x": 1.0},
        "thresholds": {"x": 2.0},
        "reason": "ok",
        "duration_s": 0.5,
    }
    fields.update(overrides)
    return StageVerdict.model_validate(fields)


def _models() -> list[BaseModel]:
    return [
        _interval(),
        Estimate(point=0.5, intervals=(_interval(),), n=3, unit="x"),
        _verdict(),
        OpCheck(
            op="o",
            kind=OpKind.EXACT,
            n=1,
            measured_max_rel=0.0,
            margin_rel=1.0,
            bug_effect_min_rel=1.0,
            bug_ratio=1.0,
            noise_ratio=0.0,
            outcome=OpOutcome.WITHIN,
        ),
        FirstDifference(step=1, tensor="t", index=(0,), ulp=1),
        UlpHistogram(n_elements=2, max_ulp=0, counts={0: 2}, first=None),
        ArbiterCheck(
            step=1,
            seed=0,
            tensor="t",
            err_fast=0.0,
            err_eager=0.0,
            slack_ulp32=1.0,
            worst_ratio=0.0,
            passed=True,
        ),
    ]


@pytest.mark.parametrize("model", _models(), ids=lambda m: type(m).__name__)
def test_every_boundary_model_round_trips_its_own_dump(model: BaseModel) -> None:
    assert type(model).model_validate(model.model_dump()) == model


@pytest.mark.parametrize("model", _models(), ids=lambda m: type(m).__name__)
def test_every_boundary_model_rejects_an_unknown_key(model: BaseModel) -> None:
    with pytest.raises(ValidationError, match="extra_forbidden"):
        _ = type(model).model_validate({**model.model_dump(), "surprise": 1})


@pytest.mark.parametrize("model", _models(), ids=lambda m: type(m).__name__)
def test_every_boundary_model_is_frozen(model: BaseModel) -> None:
    field = next(iter(type(model).model_fields))
    with pytest.raises(ValidationError, match="frozen"):
        setattr(model, field, getattr(model, field))


def test_interval_accepts_a_point_interval() -> None:
    assert _interval(lo=2.0, hi=2.0).contains(2.0)


def test_interval_rejects_lo_above_hi() -> None:
    with pytest.raises(ValidationError, match="above hi"):
        _ = _interval(lo=2.0, hi=1.0)


@pytest.mark.parametrize("level", [0.0, 1.0, -0.1, 1.5, math.nan])
def test_interval_rejects_a_level_outside_open_unit_range(level: float) -> None:
    with pytest.raises(ValidationError, match="level"):
        _ = _interval(level=level)


def test_estimate_accepts_n_of_one() -> None:
    assert Estimate(point=0.0, intervals=(), n=1, unit="x").n == 1


@pytest.mark.parametrize("n", [0, -1])
def test_estimate_rejects_n_below_one(n: int) -> None:
    with pytest.raises(ValidationError, match="greater than or equal to 1"):
        _ = Estimate(point=0.0, intervals=(), n=n, unit="x")


def test_estimate_does_not_require_the_point_inside_an_interval() -> None:
    assert Estimate(point=9.0, intervals=(_interval(),), n=2, unit="x").point == 9.0


@pytest.mark.parametrize("field", ["measured", "thresholds"])
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_stage_verdict_rejects_non_finite_values(field: str, bad: float) -> None:
    with pytest.raises(ValidationError, match="non-finite"):
        _ = _verdict(**{field: {"x": bad}})


def test_stage_verdict_accepts_empty_and_finite_values() -> None:
    assert _verdict(measured={}, thresholds={}).measured == {}


def test_ulp_histogram_accepts_an_empty_array() -> None:
    assert UlpHistogram(n_elements=0, max_ulp=0, counts={}, first=None).n_elements == 0


def test_ulp_histogram_rejects_a_negative_count() -> None:
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        _ = UlpHistogram(n_elements=1, max_ulp=1, counts={1: -1}, first=None)


def test_ulp_histogram_rejects_a_negative_n_elements() -> None:
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        _ = UlpHistogram(n_elements=-1, max_ulp=0, counts={}, first=None)
