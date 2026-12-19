"""Test kit for a new backend: subclass ``BackendContract`` and set ``factory``.

    class TestMyBackend(BackendContract):
        factory = staticmethod(MyBackend)

pytest then runs one test per numbered requirement (R1..R9), each named after its id, and a
failure prints the requirement's text and reason. ``check_backend`` is re-exported for scripts.
"""

from typing import ClassVar

import pytest

from cgeval.contract import (
    REQUIREMENTS,
    BackendFactory,
    Outcome,
    RequirementResult,
    check_backend,
)
from cgeval.core.arithmetic import Device

__all__ = ["BackendContract", "check_backend"]


class BackendContract:
    """Base class: one pytest test per backend requirement, run against ``factory``."""

    factory: ClassVar[BackendFactory]
    device: ClassVar[Device] = Device.CPU

    def pytest_generate_tests(self, metafunc: pytest.Metafunc) -> None:
        """Parametrize ``requirement_id`` over every contract requirement."""
        if "requirement_id" in metafunc.fixturenames:
            ids = [rid for rid, _, _ in REQUIREMENTS]
            metafunc.parametrize("requirement_id", ids, ids=ids)

    @pytest.fixture(scope="class")
    @classmethod
    def contract_results(cls) -> dict[str, RequirementResult]:
        """Run the kit once per subclass and index the results by requirement id."""
        results = check_backend(cls.factory, device=cls.device)
        return {r.id: r for r in results}

    def test_requirement(
        self, requirement_id: str, contract_results: dict[str, RequirementResult]
    ) -> None:
        """The backend meets one requirement."""
        result = contract_results[requirement_id]
        if result.outcome is not Outcome.MET:
            pytest.fail(f"{result.id} {result.text}: {result.reason}", pytrace=False)
