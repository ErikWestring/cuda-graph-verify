import dataclasses

import pytest
import torch

from cgeval.adapters.source_config import ExperimentConfig
from cgeval.core.errors import SeedPlanError, SpecError
from cgeval.core.spec import ModelSpec, OptimSpec, RunSpec, SeedPlan
from cgeval.core.task import TaskName, make_split

_MODEL = ModelSpec(p=113, d_model=128, n_heads=4, d_mlp=512)
_OPTIM = OptimSpec(lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=1.0)


def _run(**changes: int) -> RunSpec:
    base = RunSpec(_MODEL, _OPTIM, 0.3, 1000, 5, 100)
    return dataclasses.replace(base, **changes)


def test_d_head() -> None:
    assert _MODEL.d_head == 32


def test_heads_must_divide_d_model() -> None:
    with pytest.raises(SpecError):
        ModelSpec(p=113, d_model=30, n_heads=4, d_mlp=8)


@pytest.mark.parametrize("name", ["p", "d_model", "n_heads", "d_mlp", "n_ctx"])
def test_a_model_dimension_below_one_is_refused_by_name(name: str) -> None:
    with pytest.raises(SpecError, match=name):
        dataclasses.replace(_MODEL, **{name: 0})


@pytest.mark.parametrize(
    "changes",
    [
        {"lr": 0.0},
        {"eps": 0.0},
        {"weight_decay": -0.1},
        {"wd_spike_multiplier": 0.5},
        {"beta1": 1.0},
        {"beta2": -0.01},
    ],
)
def test_an_invalid_optimizer_value_is_refused(changes: dict[str, float]) -> None:
    with pytest.raises(SpecError):
        dataclasses.replace(_OPTIM, **changes)


@pytest.mark.parametrize("changes", [{"lr": 1e-9}, {"weight_decay": 0.0}, {"beta1": 0.0}])
def test_an_extreme_but_legal_optimizer_value_is_accepted(changes: dict[str, float]) -> None:
    assert dataclasses.replace(_OPTIM, **changes).lr > 0


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.2, 1.5])
def test_a_train_fraction_outside_the_open_unit_interval_is_refused(fraction: float) -> None:
    base = RunSpec(_MODEL, _OPTIM, 0.3, 1000, 5, 100)
    with pytest.raises(SpecError, match="train_fraction"):
        dataclasses.replace(base, train_fraction=fraction)


@pytest.mark.parametrize("changes", [{"n_steps": 0}, {"metrics_every_steps": 0}])
def test_a_zero_step_count_or_cadence_is_refused(changes: dict[str, int]) -> None:
    with pytest.raises(SpecError, match="positive"):
        _run(**changes)


def test_flush_must_be_a_multiple_of_metrics_cadence() -> None:
    with pytest.raises(SpecError):
        _run(flush_every_steps=101)


def test_digest_is_stable_and_sensitive() -> None:
    assert _run().digest() == _run().digest()
    assert _run().digest() != _run(n_steps=1001).digest()


def test_default_seed_plan_is_disjoint() -> None:
    plan = SeedPlan()
    roles = [
        set(plan.training),
        set(plan.probe),
        set(plan.canary),
        {plan.split},
        {plan.perf_order},
        {plan.bootstrap},
    ]
    assert all(roles)
    assert sum(len(r) for r in roles) == len(set[int]().union(*roles))


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"split": 3}, "training and split"),
        ({"bootstrap": 300}, "perf_order and bootstrap"),
        ({"probe": range(10, 20)}, "training and probe"),
    ],
)
def test_overlapping_roles_raise(changes: dict[str, object], named: str) -> None:
    with pytest.raises(SeedPlanError, match=named):
        dataclasses.replace(SeedPlan(), **changes)


def test_an_empty_role_raises() -> None:
    with pytest.raises(SeedPlanError, match="training is empty"):
        dataclasses.replace(SeedPlan(), training=range(0))


def test_split_matches_the_source_sizes() -> None:
    split = make_split(113, 0.3, seed=500)
    assert len(split.train_inputs) == 3830  # the source floors 12769 * 0.3
    assert len(split.train_inputs) + len(split.test_inputs) == 113 * 113


def test_the_only_task_family_is_modular_addition() -> None:
    """The harness names addition mod a prime and nothing else."""
    assert {task.name for task in TaskName} == {"MOD_ADD_113", "MOD_ADD"}
    split = make_split(13, 0.3, seed=1)
    for inputs, labels in (
        (split.train_inputs, split.train_labels),
        (split.test_inputs, split.test_labels),
    ):
        assert torch.equal(labels, (inputs[:, 0] + inputs[:, 1]) % 13)


def test_split_is_the_source_torch_permutation() -> None:
    split = make_split(13, 0.3, seed=1)
    perm = torch.randperm(13 * 13, generator=torch.Generator().manual_seed(1))
    a, b = perm[: len(split.train_inputs)] // 13, perm[: len(split.train_inputs)] % 13
    assert torch.equal(split.train_inputs[:, 0], a)
    assert torch.equal(split.train_inputs[:, 1], b)
    assert (split.train_inputs[:, 2] == 13).all()


def test_split_is_seeded_disjoint_and_labelled() -> None:
    a = make_split(13, 0.3, seed=1)
    b = make_split(13, 0.3, seed=1)
    assert torch.equal(a.train_inputs, b.train_inputs)
    train_ids = a.train_inputs[:, 0] * 13 + a.train_inputs[:, 1]
    test_ids = a.test_inputs[:, 0] * 13 + a.test_inputs[:, 1]
    assert not torch.isin(train_ids, test_ids).any()
    assert torch.equal((a.train_inputs[:, 0] + a.train_inputs[:, 1]) % 13, a.train_labels)


def test_split_rejects_an_empty_side() -> None:
    with pytest.raises(SpecError):
        make_split(13, 1.0, seed=0)


def test_a_weight_decay_spike_turns_the_source_spike_on() -> None:
    base = RunSpec(_MODEL, _OPTIM, 0.3, 1000, 5, 100)
    spiked = dataclasses.replace(base, optim=dataclasses.replace(_OPTIM, wd_spike_multiplier=2.0))
    off = ExperimentConfig.from_run_spec(base, split_seed=0, matmul_precision="highest")
    on = ExperimentConfig.from_run_spec(spiked, split_seed=0, matmul_precision="highest")
    assert not off.schedule.wd_spike.enabled
    assert on.schedule.wd_spike.enabled and on.schedule.wd_spike.multiplier == 2.0
