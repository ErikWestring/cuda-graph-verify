"""The example trainer meets the contract on a CPU; the template is a skeleton, not a backend."""

import os

import pytest

os.environ["MY_TRAINER_CPU"] = "1"  # the tests run on a CPU, whatever the host has

from cgeval.contract import CONTRACT_SPEC, Outcome, check_backend
from cgeval.core.ports import BackendName
from cgeval.testing import BackendContract
from examples.custom_backend.my_cudagraph_trainer import MyCudaGraphTrainer
from examples.custom_backend.template import MyBackend

# The kit trains the trainer once for all requirements, which a small CI runner needs seconds for.
pytestmark = pytest.mark.timeout(30)


class TestExampleLane(BackendContract):
    """One pytest test per requirement, from the kit's base class."""

    factory = staticmethod(MyCudaGraphTrainer)


def test_template_fails_loudly_until_filled_in() -> None:
    results = check_backend(MyBackend)
    assert all(r.outcome is Outcome.UNMET for r in results if r.id != "R1")
    assert any("NotImplementedError" in r.reason for r in results)


def test_template_builds_from_the_harness_arguments() -> None:
    backend = MyBackend(BackendName("my_lane"), CONTRACT_SPEC, 0)
    assert backend.name == BackendName("my_lane")
