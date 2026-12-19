"""The source's final-scalar drift read, computed from two in-memory runs.

The full-run command describes it and never grades it: the source's ``paired_drift`` over
per-seed final metrics, candidate against the eager GPU baseline, plus each run's own seed spread
as the reader's ruler.
"""

import math
from collections.abc import Sequence

import numpy as np

from cgeval.core._src_final_drift import (
    DriftRow,
    paired_drift,
)
from cgeval.core.errors import NonFiniteSeriesError
from cgeval.core.metrics import MetricName
from cgeval.core.ports import RunResult

__all__ = ["final_drift_summary", "final_spread"]

_NORMS: tuple[MetricName, ...] = (
    MetricName.NORM_W_E,
    MetricName.NORM_W_POS,
    MetricName.NORM_W_Q,
    MetricName.NORM_W_K,
    MetricName.NORM_W_V,
    MetricName.NORM_W_O,
    MetricName.NORM_W_IN,
    MetricName.NORM_W_OUT,
    MetricName.NORM_W_U,
)
_DIRECT: dict[str, MetricName] = {
    "train_loss": MetricName.TRAIN_LOSS,
    "test_loss": MetricName.TEST_LOSS,
    "test_acc": MetricName.TEST_ACC,
}


def _final_metrics(run: RunResult, seed_index: int) -> dict[str, float]:
    last = run.metrics.values[seed_index, -1].astype(np.float64)
    out = {name: float(last[col]) for name, col in _DIRECT.items()}
    out["weight_norm"] = math.sqrt(sum(float(last[col]) ** 2 for col in _NORMS))
    bad = [k for k, v in out.items() if not math.isfinite(v)]
    if bad:
        raise NonFiniteSeriesError(f"seed index {seed_index}: non-finite final {bad}")
    return out


def final_spread(run: RunResult, metrics: Sequence[str]) -> dict[str, tuple[float, float, float]]:
    """Metric -> (min, median, max) of the per-seed final values of one run."""
    finals = [_final_metrics(run, i) for i in range(len(run.metrics.seeds))]
    spread: dict[str, tuple[float, float, float]] = {}
    for metric in metrics:
        values = [f[metric] for f in finals]
        spread[metric] = (min(values), float(np.median(values)), max(values))
    return spread


def final_drift_summary(candidate: RunResult, baseline: RunResult) -> dict[str, DriftRow]:
    """Metric -> {verdict, base_mean, mean_diff} over the seed-paired final metrics."""
    if candidate.metrics.seeds != baseline.metrics.seeds:
        raise ValueError("final drift needs the same seeds in both runs")
    pairs = [
        (_final_metrics(baseline, i), _final_metrics(candidate, i))
        for i in range(len(candidate.metrics.seeds))
    ]
    return paired_drift(pairs)
