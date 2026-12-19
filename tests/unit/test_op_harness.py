import numpy as np
import pytest

from cgeval.app.api import NANDA_SPEC
from cgeval.core.numerics.margins import MarginPolicy, OpOutcome
from cgeval.core.numerics.op_harness import (
    OpCase,
    bug_effects,
    build_op_cases,
    check_op_case,
    run_op_checks,
)
from cgeval.core.planted_bugs import PlantedBug
from cgeval.core.spec import ModelSpec, OptimSpec

_MODEL = NANDA_SPEC.model
_OPTIM = OptimSpec(lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=1.0)


def test_every_op_is_within_its_margin_and_every_bug_is_far_outside() -> None:
    checks = run_op_checks(_MODEL, _OPTIM, MarginPolicy()).checks
    assert {c.op for c in checks} == {
        "attn_scores",
        "attn_out_proj",
        "attn_softmax",
        "adamw_update",
        "adamw_update_tiny_v",
        "adamw_update_step_5k",
    }
    for check in checks:
        assert check.outcome is OpOutcome.WITHIN, check
        assert check.bug_ratio >= MarginPolicy().min_bug_ratio, check


@pytest.mark.parametrize(("d_model", "n_heads", "d_mlp"), [(48, 6, 96), (64, 8, 128), (24, 3, 48)])
def test_the_softmax_grade_does_not_depend_on_the_head_count(
    d_model: int, n_heads: int, d_mlp: int
) -> None:
    model = ModelSpec(p=23, d_model=d_model, n_heads=n_heads, d_mlp=d_mlp)
    checks = run_op_checks(model, _OPTIM, MarginPolicy()).checks
    softmax = next(c for c in checks if c.op == "attn_softmax")
    assert softmax.outcome is OpOutcome.WITHIN, softmax


def test_every_arithmetic_bug_of_the_op_level_is_covered() -> None:
    cases = build_op_cases(_MODEL, _OPTIM, MarginPolicy())
    covered = {bug for case in cases for bug in case.bugs}
    assert covered == {
        PlantedBug.MISSING_INV_SQRT_D_HEAD,
        PlantedBug.HEAD_TRANSPOSED_W_O,
        PlantedBug.MASK_OFF_BY_ONE,
        PlantedBug.NO_WEIGHT_DECAY,
        PlantedBug.WRONG_BETA2,
        PlantedBug.STALE_STEP_COUNTER,
        PlantedBug.BIAS_CORRECTION_OFF_BY_ONE,
        PlantedBug.ONE_SEED_WD_MULTIPLIER,
        PlantedBug.ADAMW_EPS_1E7,
        PlantedBug.WD_OFF_AFTER_5K,
        PlantedBug.ATTN_SCALE_USES_D_MODEL,
    }


def test_a_case_without_a_bug_is_rejected() -> None:
    case = build_op_cases(_MODEL, _OPTIM, MarginPolicy())[0]
    bare = OpCase(case.name, case.margin, case.oracle, case.fast, {})
    with pytest.raises(ValueError, match="no planted bug"):
        _ = check_op_case(bare, MarginPolicy())


def test_a_fast_side_that_is_wrong_is_exceeded() -> None:
    case = build_op_cases(_MODEL, _OPTIM, MarginPolicy())[0]
    broken = OpCase(case.name, case.margin, case.oracle, case.oracle * 1.01, case.bugs)
    assert check_op_case(broken, MarginPolicy()).outcome is OpOutcome.EXCEEDED


def test_a_non_finite_bug_output_is_rejected() -> None:
    case = build_op_cases(_MODEL, _OPTIM, MarginPolicy())[0]
    bug = next(iter(case.bugs))
    nan_bugs = {bug: case.oracle * np.float32("nan")}
    nan_case = OpCase(case.name, case.margin, case.oracle, case.fast, nan_bugs)
    with pytest.raises(ValueError, match="non-finite bug effect"):
        _ = check_op_case(nan_case, MarginPolicy())


def test_attention_scale_from_d_model_is_far_outside_the_scores_margin() -> None:
    scores = next(
        c for c in build_op_cases(_MODEL, _OPTIM, MarginPolicy()) if c.name == "attn_scores"
    )
    assert check_op_case(scores, MarginPolicy()).outcome is OpOutcome.WITHIN
    assert bug_effects(scores)[PlantedBug.ATTN_SCALE_USES_D_MODEL] >= 10.0
