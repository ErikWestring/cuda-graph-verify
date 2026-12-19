from collections.abc import Callable
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
import torch

from cgeval.adapters.backends._checkpoint import CheckpointTimer, load_checkpoint
from cgeval.adapters.backends.eager import EagerBackend
from cgeval.app.registry import build_backend
from cgeval.core.errors import BackendError, UnknownBackendError
from cgeval.core.ports import BackendName, CheckpointPolicy, MemorySink
from cgeval.core.spec import OptimSpec, RunSpec
from tiny_model import TINY_MODEL

pytestmark = pytest.mark.e2e

_SPEC = RunSpec(
    TINY_MODEL,
    OptimSpec(lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=1.0),
    0.3,
    30,
    5,
    5,
)
_SPLIT_SEED = 500
_EAGER_MODULE = "cgeval.adapters.backends.eager"
_STEP_TARGET = f"{_EAGER_MODULE}.train_step"
real_step: Callable[..., object] = import_module(_EAGER_MODULE).train_step
_EVERY_STEP = 1e-9  # every step is due: a checkpoint after each one


class _Killed(Exception):
    pass


def test_a_killed_run_resumes_bit_for_bit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    baseline = EagerBackend(BackendName.CPU, _SPEC, _SPLIT_SEED).train((0, 1), MemorySink())
    policy = CheckpointPolicy(tmp_path, _EVERY_STEP)
    calls = 0

    def dying_step(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        if calls == 40:  # seed 0 has 30 steps: this is step 10 of seed 1
            raise _Killed
        return real_step(*args, **kwargs)

    monkeypatch.setattr(_STEP_TARGET, dying_step)
    with pytest.raises(_Killed):
        EagerBackend(BackendName.CPU, _SPEC, _SPLIT_SEED, policy).train((0, 1), MemorySink())
    monkeypatch.setattr(_STEP_TARGET, real_step)
    resumed = EagerBackend(BackendName.CPU, _SPEC, _SPLIT_SEED, policy).train((0, 1), MemorySink())
    assert np.array_equal(resumed.metrics.values, baseline.metrics.values)
    for seed in (0, 1):
        for key, tensor in baseline.final_states[seed].params.items():
            assert resumed.final_states[seed].params[key].equal(tensor)
        for key, tensor in baseline.final_states[seed].adam_v.items():
            assert resumed.final_states[seed].adam_v[key].equal(tensor)


def test_a_finished_run_leaves_no_checkpoint(tmp_path: Path) -> None:
    policy = CheckpointPolicy(tmp_path, _EVERY_STEP)
    EagerBackend(BackendName.CPU, _SPEC, _SPLIT_SEED, policy).train((0,), MemorySink())
    assert list(tmp_path.glob("*.pt")) == []


def test_a_checkpoint_of_another_spec_is_not_loaded(tmp_path: Path) -> None:
    policy = CheckpointPolicy(tmp_path, _EVERY_STEP)
    other = RunSpec(_SPEC.model, _SPEC.optim, 0.3, 20, 5, 5)
    assert other.digest() != _SPEC.digest()
    assert EagerBackend(BackendName.CPU, other, _SPLIT_SEED, policy).checkpoint_file(0) != (
        EagerBackend(BackendName.CPU, _SPEC, _SPLIT_SEED, policy).checkpoint_file(0)
    )


def test_a_checkpoint_of_another_data_split_is_not_loaded(tmp_path: Path) -> None:
    policy = CheckpointPolicy(tmp_path, _EVERY_STEP)
    assert EagerBackend(BackendName.CPU, _SPEC, _SPLIT_SEED + 1, policy).checkpoint_file(0) != (
        EagerBackend(BackendName.CPU, _SPEC, _SPLIT_SEED, policy).checkpoint_file(0)
    )


def test_the_policy_rejects_a_non_positive_interval(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="every_s"):
        CheckpointPolicy(tmp_path, 0.0)


def test_the_timer_is_due_only_after_its_interval() -> None:
    assert not CheckpointTimer(3600.0).due()
    assert CheckpointTimer(_EVERY_STEP).due()


def test_only_an_eager_trainer_takes_a_checkpoint(tmp_path: Path) -> None:
    with pytest.raises(UnknownBackendError, match="eager-trainer feature, not 'cudagraph'"):
        build_backend(BackendName.CUDAGRAPH, _SPEC, _SPLIT_SEED, CheckpointPolicy(tmp_path, 60.0))


_CHECKPOINT_PAYLOADS: dict[str, object] = {
    "a_list": [1, 2, 3],
    "wrong_keys": {"step": 1, "rows": torch.zeros(1)},
    "malformed_step": {
        "step": "7",
        "rows": torch.zeros(1),
        "model": {},
        "optimizer": {},
        "probe": {},
    },
    "malformed_rows": {"step": 7, "rows": [0.0], "model": {}, "optimizer": {}, "probe": {}},
}


@pytest.mark.parametrize("name", sorted(_CHECKPOINT_PAYLOADS))
def test_a_file_that_is_not_a_cgeval_checkpoint_is_refused(tmp_path: Path, name: str) -> None:
    path = tmp_path / "ck.pt"
    torch.save(_CHECKPOINT_PAYLOADS[name], path)
    with pytest.raises(BackendError, match=r"checkpoint|malformed"):
        _ = load_checkpoint(path)


def test_a_missing_checkpoint_file_loads_as_none(tmp_path: Path) -> None:
    assert load_checkpoint(tmp_path / "absent.pt") is None
