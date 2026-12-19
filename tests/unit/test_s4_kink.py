from dataclasses import replace
from typing import cast

import numpy as np

from cgeval.app.api import NANDA_SPEC
from cgeval.app.eval_train import TrainContext
from cgeval.app.stages._s4_kink import flip_allowance
from cgeval.app.stages.s4_one_step import _initial_state
from cgeval.core.numerics.margins import MarginPolicy
from cgeval.core.spec import SeedPlan
from tiny_model import TINY_MODEL


class _Ctx:
    spec = replace(NANDA_SPEC, model=TINY_MODEL)


def test_a_wide_threshold_gives_an_allowance_and_a_zero_one_gives_none() -> None:
    split = SeedPlan.of(8).split
    state = _initial_state(cast(TrainContext, _Ctx), 100)
    wide = flip_allowance(_Ctx.spec, split, state, MarginPolicy(arbiter_kink_ulps=1e9))
    none = flip_allowance(_Ctx.spec, split, state, MarginPolicy(arbiter_kink_ulps=0.0))
    assert max(float(a.max()) for a in wide.values()) > 0.0
    assert all(float(a.max()) == 0.0 for a in none.values())
    assert set(wide) == {f"grad.{n}" for n in state.params}


def test_the_allowance_keeps_every_gradient_shape() -> None:
    split = SeedPlan.of(8).split
    state = _initial_state(cast(TrainContext, _Ctx), 100)
    allow = flip_allowance(_Ctx.spec, split, state, MarginPolicy(arbiter_kink_ulps=1e9))
    assert all(allow[f"grad.{n}"].shape == p.shape for n, p in state.params.items())
    assert all(np.isfinite(a).all() for a in allow.values())
