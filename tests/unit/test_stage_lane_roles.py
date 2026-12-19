"""Stages pick the reference and the comparator from Capabilities, so a user lane name works."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import cast

import pytest

from cgeval.app.eval_train import TrainContext
from cgeval.app.stages._lanes import comparator, reference_on, require_reference_on
from cgeval.core.arithmetic import ArithmeticKey, Device, Impl, MatmulPrecision
from cgeval.core.errors import CgevalError
from cgeval.core.ports import BackendName, Capabilities, Role


@dataclass
class _Lane:
    role: Role
    device: Device

    def capabilities(self) -> Capabilities:
        key = ArithmeticKey(Impl.ORACLE, self.device, MatmulPrecision.FP32)
        return Capabilities(key, self.role, 1, None)


def _ctx(lanes: dict[str, _Lane]) -> TrainContext:
    backends = {BackendName(n): lane for n, lane in lanes.items()}
    return cast(TrainContext, SimpleNamespace(backends=backends))


def test_the_reference_is_found_by_role_and_device_under_any_name() -> None:
    ctx = _ctx(
        {
            "my_cpu": _Lane(Role.REFERENCE, Device.CPU),
            "my_gpu": _Lane(Role.REFERENCE, Device.CUDA),
            "mine": _Lane(Role.UNDER_TEST, Device.CUDA),
        }
    )
    assert reference_on(ctx, Device.CUDA) == BackendName("my_gpu")
    assert require_reference_on(ctx, Device.CPU) == BackendName("my_cpu")


def test_a_missing_reference_is_none_or_a_named_error() -> None:
    ctx = _ctx({"mine": _Lane(Role.UNDER_TEST, Device.CUDA)})
    assert reference_on(ctx, Device.CUDA) is None
    with pytest.raises(CgevalError, match="reference trainer on cuda"):
        _ = require_reference_on(ctx, Device.CUDA)


def test_the_comparator_is_found_by_role_under_any_name() -> None:
    ctx = _ctx(
        {"ref": _Lane(Role.REFERENCE, Device.CUDA), "ro": _Lane(Role.COMPARATOR, Device.CUDA)}
    )
    assert comparator(ctx) == BackendName("ro")
    assert comparator(_ctx({"ref": _Lane(Role.REFERENCE, Device.CUDA)})) is None
