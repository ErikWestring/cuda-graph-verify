from pathlib import Path

import pytest

from cgeval.app.api import NANDA_SPEC
from cgeval.app.registry import BACKENDS, build_backend, implemented_backends
from cgeval.core.errors import UnknownBackendError
from cgeval.core.ports import BackendName, CheckpointPolicy
from cgeval.core.spec import OptimSpec, RunSpec

_SPEC = RunSpec(
    NANDA_SPEC.model,
    OptimSpec(lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=1.0),
    0.3,
    20,
    10,
    10,
)


def test_every_registered_lane_is_a_backend_name_and_listed_in_order() -> None:
    assert set(BACKENDS) <= set(BackendName)
    assert list(implemented_backends()) == [n for n in BackendName if n in BACKENDS]


def test_an_unbuilt_lane_is_refused_with_the_available_list() -> None:
    missing = next(n for n in BackendName if n not in BACKENDS)
    with pytest.raises(UnknownBackendError, match="available"):
        build_backend(missing, _SPEC, 0)


def test_the_cpu_lane_builds_a_backend_that_reports_its_name() -> None:
    backend = build_backend(BackendName.CPU, _SPEC, 0)
    assert backend.name is BackendName.CPU


def test_a_checkpoint_policy_is_refused_for_a_lane_that_is_not_eager(tmp_path: Path) -> None:
    policy = CheckpointPolicy(tmp_path, 60.0)
    with pytest.raises(UnknownBackendError, match="eager-trainer feature"):
        build_backend(BackendName.CUDAGRAPH, _SPEC, 0, policy)


def test_a_checkpoint_policy_reaches_an_eager_lane(tmp_path: Path) -> None:
    backend = build_backend(BackendName.CPU, _SPEC, 0, CheckpointPolicy(tmp_path, 60.0))
    assert backend.name is BackendName.CPU
