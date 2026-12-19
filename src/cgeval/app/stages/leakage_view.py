"""The source's lane-leakage verdict on a lane: do the seeds of one batch influence each other?

Test A (batched against singleton): the seeds trained together against each trained alone, graded
by the source's ``grade_batch_vs_singleton`` on ``total_param_norm`` at the run's last metric
step. ``grad_cos_sim`` is a column of the source's capture lane only, so the grader skips it on
these rows.

Test B (canary): the batch rerun with lane ``CANARY_LANE`` swapped to ``CANARY_SEED``; every other
seed must stay bit-identical in every metric column (``grade_canary``).

``adjudicate_leakage`` combines them as the source does: a canary failure is a FAIL, a Test A
failure alone is a WARN (numeric noise, lanes independent).
"""

from collections.abc import Sequence

from cgeval.core._src_leakage import adjudicate_leakage, grade_batch_vs_singleton, grade_canary
from cgeval.core._src_preflight import CheckResult
from cgeval.core._src_thresholds import CANARY_LANE, CANARY_SEED
from cgeval.core.metrics import MetricName
from cgeval.core.ports import MemorySink, RunResult, TrainerBackend

__all__ = ["lane_leakage"]


def _rows(run: RunResult, seed_index: int, columns: Sequence[MetricName]) -> list[dict[str, float]]:
    """The seed's metric rows as the dicts the source graders read."""
    return [
        {
            "step": int(step),
            **{c.name.lower(): float(run.metrics.values[seed_index, row, c]) for c in columns},
        }
        for row, step in enumerate(run.metrics.steps)
    ]


def _test_a(lane: TrainerBackend, batched: RunResult, seeds: Sequence[int]) -> list[CheckResult]:
    columns = (MetricName.TOTAL_PARAM_NORM,)
    batched_rows = {seed: _rows(batched, i, columns) for i, seed in enumerate(seeds)}
    singles_rows = {seed: _rows(lane.train((seed,), MemorySink()), 0, columns) for seed in seeds}
    checkpoint = int(batched.metrics.steps[-1])
    return grade_batch_vs_singleton(batched_rows, singles_rows, checkpoints=(checkpoint,))


def _test_b(lane: TrainerBackend, batched: RunResult, seeds: Sequence[int]) -> list[CheckResult]:
    swapped = list(seeds)
    swapped[CANARY_LANE] = CANARY_SEED
    canary = lane.train(tuple(swapped), MemorySink())
    columns = tuple(MetricName)
    rows_a = {seed: _rows(batched, i, columns) for i, seed in enumerate(seeds)}
    rows_b = {seed: _rows(canary, i, columns) for i, seed in enumerate(swapped)}
    return grade_canary(rows_a, rows_b, swapped_lane_seed=seeds[CANARY_LANE])


def lane_leakage(lane: TrainerBackend, batched: RunResult, seeds: Sequence[int]) -> CheckResult:
    """The adjudicated leakage verdict; ``batched`` is the lane's run of all ``seeds`` at once."""
    if len(seeds) <= CANARY_LANE:
        raise ValueError(f"leakage needs more than {CANARY_LANE} seeds, got {len(seeds)}")
    return adjudicate_leakage(_test_a(lane, batched, seeds), _test_b(lane, batched, seeds))
