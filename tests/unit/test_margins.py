import math

import numpy as np
import pytest

from cgeval.core.errors import MarginInputError
from cgeval.core.numerics.margins import MarginPolicy, OpKind, OpOutcome

_ONE = np.ones(1)
_POLICY = MarginPolicy()


@pytest.mark.parametrize(
    ("n", "m_elements", "expected"),
    [
        (128, 430_000, 9.3e-6),
        (512, 300_000, 1.9e-5),
        (32, 100_000, 3.8e-6),
        (3831, 100_000, 5.3e-5),
    ],
)
def test_inner_product_margin_matches_the_adr_values(
    n: int, m_elements: int, expected: float
) -> None:
    margin = _POLICY.margin(OpKind.INNER_PRODUCT, n, m_elements, _ONE)
    assert math.isclose(float(margin.probabilistic[0]), expected, rel_tol=0.03)


def test_deterministic_bound_caps_the_probabilistic_one_for_short_sums() -> None:
    margin = _POLICY.margin(OpKind.INNER_PRODUCT, 32, 100_000, _ONE)
    assert margin.probabilistic[0] == margin.deterministic[0]


def test_margin_scales_linearly_with_the_operand_scale() -> None:
    small = _POLICY.margin(OpKind.INNER_PRODUCT, 128, 1000, np.array([1.0]))
    big = _POLICY.margin(OpKind.INNER_PRODUCT, 128, 1000, np.array([8.0]))
    assert math.isclose(float(big.probabilistic[0]), 8 * float(small.probabilistic[0]))


def test_adamw_margin_is_2k_u_of_the_scale() -> None:
    margin = _POLICY.margin(OpKind.ADAMW, 1, 1, _ONE)
    assert math.isclose(float(margin.deterministic[0]), 20 * 2.0**-24)


def test_softmax_rounding_term_is_relative_to_the_probability() -> None:
    p = np.array([0.9, 1e-6])
    shift = np.array([0.5, 20.0])
    margin = _POLICY.softmax_margin(OpKind.SOFTMAX, 3, np.zeros(2), p, shift)
    c_f_u = (2 * _POLICY.exp_log_ulp + 3 + 2) * 2.0**-24
    expected = 2 * (c_f_u + 2.0**-24 * shift) * p
    np.testing.assert_allclose(margin.deterministic, expected, rtol=1e-15, atol=0.0)


def test_log_softmax_rounding_term_is_absolute_plus_the_subtraction() -> None:
    magnitude = np.array([4.0])
    shift = np.array([3.0])
    margin = _POLICY.softmax_margin(OpKind.LOG_SOFTMAX, 3, np.zeros(1), magnitude, shift)
    u = 2.0**-24
    expected = 2 * ((2 * _POLICY.exp_log_ulp + 3 + 2) * u + u * (4.0 + 3.0))
    assert math.isclose(float(margin.deterministic[0]), expected)


def test_softmax_kinds_are_refused_by_the_scalar_margin_and_vice_versa() -> None:
    with pytest.raises(MarginInputError):
        _POLICY.margin(OpKind.SOFTMAX, 3, 1, _ONE)
    with pytest.raises(MarginInputError):
        _POLICY.softmax_margin(OpKind.INNER_PRODUCT, 3, _ONE, _ONE, _ONE)


def test_exact_ops_have_a_zero_margin() -> None:
    assert not _POLICY.margin(OpKind.EXACT, 1, 1, _ONE).deterministic.any()


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_scale_is_rejected(bad: float) -> None:
    with pytest.raises(MarginInputError):
        _POLICY.margin(OpKind.INNER_PRODUCT, 8, 8, np.array([bad]))


def test_alpha_outside_the_unit_interval_is_rejected() -> None:
    with pytest.raises(MarginInputError):
        MarginPolicy(alpha=1.5)


def _grade(measured: float, bug: float, kind: OpKind = OpKind.INNER_PRODUCT) -> OpOutcome:
    margin = _POLICY.margin(kind, 128, 430_000, _ONE)
    return _POLICY.grade(op="x", margin=margin, measured_max=measured, bug_effect_min=bug).outcome


def test_grade_within_when_noise_is_well_under_the_margin_and_a_bug_is_far_above() -> None:
    assert _grade(measured=2e-6, bug=1e-3) is OpOutcome.WITHIN


def test_grade_exceeded_above_the_deterministic_bound() -> None:
    assert _grade(measured=1e-4, bug=1e-3) is OpOutcome.EXCEEDED


def test_grade_assumption_violated_between_the_two_bounds() -> None:
    assert _grade(measured=1.2e-5, bug=1e-3) is OpOutcome.ASSUMPTION_VIOLATED


def test_grade_too_tight_when_the_margin_is_under_twice_the_noise() -> None:
    assert _grade(measured=6e-6, bug=1e-3) is OpOutcome.TOO_TIGHT


def test_grade_vacuous_when_a_bug_would_hide_inside_the_margin() -> None:
    assert _grade(measured=2e-6, bug=5e-5) is OpOutcome.VACUOUS


def test_grade_vacuous_when_the_margin_is_over_1000_times_the_noise() -> None:
    assert _grade(measured=1e-9, bug=1e-3) is OpOutcome.VACUOUS


def test_the_policy_constants_are_the_prd_values() -> None:
    p = MarginPolicy()
    got = (p.alpha, p.unit_roundoff, p.adamw_flops_k, p.exp_log_ulp, p.arbiter_factor)
    assert got == (0.01, 2.0**-24, 10, 2.0, 2.0)
    assert (p.min_bug_ratio, p.min_noise_ratio, p.max_noise_ratio) == (10.0, 2.0, 1000.0)


def test_grade_exact_requires_zero_difference() -> None:
    assert _grade(0.0, 1.0, OpKind.EXACT) is OpOutcome.WITHIN
    assert _grade(1e-30, 1.0, OpKind.EXACT) is OpOutcome.EXCEEDED


@pytest.mark.parametrize("bad", [math.nan, math.inf])
@pytest.mark.parametrize("kind", [OpKind.EXACT, OpKind.INNER_PRODUCT])
def test_a_non_finite_measurement_is_exceeded(bad: float, kind: OpKind) -> None:
    assert _grade(bad, 1.0, kind) is OpOutcome.EXCEEDED


@pytest.mark.parametrize(("n", "m_elements"), [(0, 1), (1, 0), (-3, 5)])
def test_a_non_positive_length_or_element_count_is_refused(n: int, m_elements: int) -> None:
    with pytest.raises(MarginInputError, match="positive"):
        _POLICY.margin(OpKind.INNER_PRODUCT, n, m_elements, _ONE)


def test_a_reduction_so_long_that_n_u_reaches_one_has_a_vacuous_bound() -> None:
    n_vacuous = int(1 / _POLICY.unit_roundoff)
    with pytest.raises(MarginInputError, match="vacuous"):
        _POLICY.gamma(n_vacuous)
    assert _POLICY.gamma(n_vacuous - 1) > 0


@pytest.mark.parametrize("n", [0, -1])
def test_a_softmax_over_no_scores_is_refused(n: int) -> None:
    with pytest.raises(MarginInputError, match="n must be positive"):
        _POLICY.softmax_margin(OpKind.SOFTMAX, n, _ONE, _ONE, _ONE)
