"""Golden trajectory: the CPU lane's 5-step run reproduces its committed arrays bit for bit.

Complements the single-step oracle checks: a drift in the optimizer, data order, init or metric
code changes some step's row and fails here. Oracle (``playbook_test_strategy.md`` Sec 3 step 5):
golden master. Regenerate with ``python tests/unit/golden_trajectory.py`` on an intended change.
"""

import numpy as np
import pytest
from golden_trajectory import (
    GOLDEN_LANES,
    golden_machine,
    golden_run,
    golden_values,
    load_golden,
    machine_key,
)

from cgeval.adapters.backends.cudagraph import CudaGraphBackend
from cgeval.adapters.backends.eager import EagerBackend
from cgeval.core.errors import CrossArithmeticError
from cgeval.core.ports import BackendName, BitwisePair


@pytest.mark.timeout(30)  # committed full-size golden, about 5 s on one thread; p cannot shrink
@pytest.mark.parametrize("lane", GOLDEN_LANES)
def test_the_lane_reproduces_its_golden_trajectory(lane: BackendName) -> None:
    """Bit for bit on the machine that wrote the fixture; elsewhere within float32 kernel noise."""
    golden = load_golden(lane)
    now = golden_values(lane)
    assert now.shape == golden.shape
    if golden_machine(lane) == machine_key():
        assert now.tobytes() == golden.tobytes()
    else:
        # Another CPU's kernels moved a 5-step run by up to 0.6% (a CI runner against the fixture).
        np.testing.assert_allclose(now, golden, rtol=1e-2, atol=1e-6)


def test_a_changed_seed_changes_the_trajectory() -> None:
    lane = GOLDEN_LANES[0]
    golden = load_golden(lane)
    assert not np.array_equal(golden[0], golden[1])  # the two seeds are different runs


@pytest.mark.gpu
def test_the_cudagraph_lane_replays_its_own_trajectory_bit_for_bit() -> None:
    """Eager and graph capture carry different arithmetic keys, so a bitwise pair is refused
    (``CrossArithmeticError``, by design); the graph lane is held to its own replay instead."""
    first = golden_run(CudaGraphBackend, BackendName.CUDAGRAPH)
    again = golden_run(CudaGraphBackend, BackendName.CUDAGRAPH)
    assert BitwisePair.of(first, again).compare().max_ulp == 0


@pytest.mark.gpu
def test_a_bitwise_pair_across_eager_and_graph_capture_is_refused() -> None:
    eager = golden_run(EagerBackend, BackendName.EAGER_GPU)
    graph = golden_run(CudaGraphBackend, BackendName.CUDAGRAPH)
    with pytest.raises(CrossArithmeticError):
        _ = BitwisePair.of(graph, eager).compare()
