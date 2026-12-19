"""The S4 detection floor script: a correct trainer passes, a planted setting error fails.

It runs the Nanda model for 2 steps. The p=113 floors are in
``docs/method/parity_and_similarity_runs.md``: noise 0.292, and a 1% lr error reads 2.29.
"""

import pytest

from cgeval.app.s4_probe import off_by, worst_ratio
from cgeval.core.spec import RunSpec, SeedPlan

# Two Nanda-model runs per test (about 6 s on one CPU core); the default 5 s leaves no room.
pytestmark = pytest.mark.timeout(30)


@pytest.mark.parametrize("setting", ["lr", "one_weight", "softmax"])
@pytest.mark.parametrize(("delta", "fails"), [(0.0, False), (0.1, True)])
def test_s4_fails_only_a_planted_error(
    short_spec: RunSpec, setting: str, delta: float, fails: bool
) -> None:
    ratio = worst_ratio(short_spec, setting, delta, SeedPlan(probe=range(100, 101)))
    assert (ratio > 1) is fails


def test_s4_fails_a_trainer_that_nearly_skips_every_update(short_spec: RunSpec) -> None:
    """lr cut to 1% of its value (a spec refuses 0) is a near-skipped update: S4 must fail it."""
    ratio = worst_ratio(short_spec, "lr", -0.99, SeedPlan(probe=range(100, 101)))
    assert ratio > 1


@pytest.mark.parametrize("setting", ["lr", "weight_decay", "eps", "beta1", "beta2"])
def test_off_by_moves_only_the_named_setting(short_spec: RunSpec, setting: str) -> None:
    optim = short_spec.optim
    moved = off_by(optim, setting, 0.1)
    changed = [
        name
        for name in ("lr", "weight_decay", "eps", "beta1", "beta2")
        if getattr(moved, name) != getattr(optim, name)
    ]
    assert changed == [setting]


def test_an_unknown_setting_is_refused(short_spec: RunSpec) -> None:
    with pytest.raises(ValueError, match="unknown optimizer setting"):
        _ = off_by(short_spec.optim, "momentum", 0.1)
