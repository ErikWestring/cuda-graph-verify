import numpy as np

from cgeval.core.numerics.arbiter_floor import moment_floors, step_floors
from cgeval.core.numerics.margins import MarginPolicy

_P = MarginPolicy()
_LR = 1e-3


def _u(x: float) -> float:
    return float(np.spacing(np.float32(x)))


def _ref() -> dict[str, np.ndarray]:
    return {
        "loss": np.array([4.7]),
        "logits": np.array([0.4, -0.2]),
        "grad.w": np.array([0.5, -0.25]),
        "grad.b_K": np.array([1e-21, 0.0]),  # zero in exact arithmetic: rounding noise
        "param.w": np.array([0.05, -0.02]),
        "param.b_K": np.array([1e-4, 2e-4]),
    }


def _flip(b_in_change: float = 0.0) -> dict[str, np.ndarray]:
    return {
        "grad.w": np.zeros(2),
        "grad.b_K": np.zeros(2),
        "grad.b_in": np.array([b_in_change, 0.0]),
    }


def test_loss_and_logits_use_their_own_scale() -> None:
    floors = step_floors(_ref(), _LR, _P, _flip())
    assert floors["loss"][0] == _P.arbiter_k_loss * _u(4.7)
    assert floors["logits"][0] == _P.arbiter_k_logits * _u(0.4)


def test_every_gradient_uses_the_largest_gradient_of_the_step() -> None:
    floors = step_floors(_ref(), _LR, _P, _flip())
    assert floors["grad.b_K"][0] == floors["grad.w"][0] == _P.arbiter_k_grad * _u(0.5)


def test_a_parameter_with_a_noise_gradient_gets_the_adam_lr_allowance() -> None:
    floors = step_floors(_ref(), _LR, _P, _flip())
    base = _P.arbiter_k_param * _u(0.05)
    assert floors["param.b_K"][0] == base + _P.arbiter_adam_lr_factor * _LR
    assert floors["param.w"][0] == base


def test_every_floor_is_positive_and_shaped_like_its_tensor() -> None:
    ref = _ref()
    for name, floor in step_floors(ref, _LR, _P, _flip()).items():
        assert floor.shape == ref[name].shape and (floor > 0).all()


def test_a_gate_flip_widens_that_gradient_and_gives_its_parameter_the_adam_allowance() -> None:
    ref = _ref() | {"grad.b_in": np.array([1e-3, 2e-3]), "param.b_in": np.array([0.1, 0.2])}
    flip = _flip(b_in_change=2e-5)
    floors = step_floors(ref, _LR, _P, flip)
    plain = step_floors(ref, _LR, _P, _flip())
    assert floors["grad.b_in"][0] == plain["grad.b_in"][0] + _P.arbiter_flip_factor * 2e-5
    assert floors["grad.b_in"][1] == plain["grad.b_in"][1]
    share = 2e-5 / 1e-3  # the flip against the gradient: Adam passes that share into the step
    expected = plain["param.b_in"][0] + _P.arbiter_adam_lr_factor * _LR * share
    assert np.isclose(floors["param.b_in"][0], expected, rtol=1e-12)
    assert floors["param.b_in"][1] == plain["param.b_in"][1]


def test_a_flip_as_large_as_the_gradient_gives_the_full_adam_allowance() -> None:
    ref = _ref() | {"grad.b_in": np.array([1e-3, 2e-3]), "param.b_in": np.array([0.1, 0.2])}
    floors = step_floors(ref, _LR, _P, _flip(b_in_change=5e-3))
    plain = step_floors(ref, _LR, _P, _flip())
    assert np.isclose(
        floors["param.b_in"][0], plain["param.b_in"][0] + _P.arbiter_adam_lr_factor * _LR
    )


def test_a_skipped_update_gets_no_adam_allowance_where_nothing_flipped() -> None:
    floors = step_floors(_ref(), _LR, _P, _flip())  # grad.w is large, no flip anywhere
    assert floors["param.w"][0] == _P.arbiter_k_param * _u(0.05)


def test_a_skipped_update_is_larger_than_the_floor_so_it_is_caught() -> None:
    # A lane that skips the AdamW step leaves the parameter off by about one lr step.
    floors = step_floors(_ref(), _LR, _P, _flip())
    assert 10 * floors["param.w"][0] < _LR


def test_moment_floors_carry_the_gradient_floor_through_the_adamw_update() -> None:
    ref = _ref() | {"adam_m.w": np.array([0.05, -0.02]), "adam_v.w": np.array([5e-3, 1e-3])}
    ref |= {"adam_m.b_K": np.array([1e-22, 0.0]), "adam_v.b_K": np.array([0.0, 0.0])}
    grad = step_floors(_ref(), _LR, _P, _flip())
    floors = moment_floors(ref, grad, (0.9, 0.98), _P)
    dg = grad["grad.w"]
    assert np.allclose(floors["adam_m.w"], _P.arbiter_k_grad * _u(0.05) + 0.1 * dg, rtol=1e-12)
    expected_v = _P.arbiter_k_grad * _u(5e-3) + 0.02 * dg * (2 * np.abs(ref["grad.w"]) + dg)
    assert np.allclose(floors["adam_v.w"], expected_v, rtol=1e-12)
    assert set(floors) == {"adam_m.w", "adam_v.w", "adam_m.b_K", "adam_v.b_K"}
    assert all((f > 0).all() for f in floors.values())
