"""Cap CPU threads per pytest process, so ``-n N`` costs N cores and not N times every core.

torch, BLAS and OpenMP each start one thread per core by default. With pytest-xdist every worker
does the same, and a run with 5 workers on a 32-core host loads it far past 100. The caps are set
before torch is first imported. A caller's own value is overwritten: float sums depend on the
thread count, and the CPU golden trajectory is compared bit for bit.
"""

import os

import pytest

from cgeval.core.spec import RunSpec

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_name] = "1"

# The 5 s default in pyproject.toml is for the fast gate; an e2e test is a full run of minutes.
_E2E_TIMEOUT_S = 600
# A shared CI runner has slower cores than the dev box the budgets were set on; CI sets this > 1.
_TIMEOUT_SCALE_ENV = "CGEVAL_TEST_TIMEOUT_SCALE"


def _timeout_scale() -> float:
    raw = os.environ.get(_TIMEOUT_SCALE_ENV, "1")
    try:
        scale = float(raw)
    except ValueError as err:
        raise pytest.UsageError(f"{_TIMEOUT_SCALE_ENV}={raw!r} is not a number") from err
    if scale < 1:
        raise pytest.UsageError(f"{_TIMEOUT_SCALE_ENV}={raw!r} must be >= 1")
    return scale


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Give every e2e test without its own timeout marker the e2e budget; scale every budget."""
    scale = _timeout_scale()
    default_s = float(str(config.getini("timeout")))
    for item in items:
        marker = item.get_closest_marker("timeout")
        if marker is not None:
            budget_s = float(marker.args[0])
        elif item.get_closest_marker("e2e"):
            budget_s = _E2E_TIMEOUT_S
        else:
            budget_s = default_s
        if marker is None or scale != 1:
            item.add_marker(pytest.mark.timeout(budget_s * scale), append=False)


@pytest.fixture(scope="session")
def short_spec() -> RunSpec:
    """The canary spec: the Nanda model for 2 steps; every canary still fires."""
    from cgeval.app.canary import CANARY_SPEC

    return CANARY_SPEC
