from dataclasses import replace
from pathlib import Path

import pytest

from cgeval.adapters.config import load_config
from cgeval.app.api import NANDA_SPEC
from cgeval.core.errors import SeedPlanError, SpecError
from cgeval.core.spec import SeedPlan

_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "nanda-113.toml"


def test_a_plan_of_n_seeds_has_n_in_each_role() -> None:
    plan = SeedPlan.of(6)
    assert (len(plan.training), len(plan.probe), len(plan.canary)) == (6, 6, 6)
    assert plan.training[0] == 0 and plan.probe[0] == 100 and plan.canary[0] == 200


def test_the_default_plan_is_the_sixteen_seed_plan() -> None:
    assert SeedPlan.of(16) == SeedPlan()


def test_a_plan_with_no_seeds_or_overlapping_roles_is_refused() -> None:
    with pytest.raises(SeedPlanError):
        _ = SeedPlan.of(0)
    with pytest.raises(SeedPlanError):
        _ = SeedPlan.of(101)


def test_a_spec_needs_enough_seeds_for_the_leakage_canary() -> None:
    assert NANDA_SPEC.n_seeds == 16
    with pytest.raises(SpecError, match="n_seeds"):
        _ = replace(NANDA_SPEC, n_seeds=7)
    assert replace(NANDA_SPEC, n_seeds=8).n_seeds == 8


def test_the_shipped_config_sets_its_seed_count_and_steps() -> None:
    spec = load_config(_CONFIG).to_spec()
    assert (spec.n_seeds, spec.n_steps) == (8, 1000)
