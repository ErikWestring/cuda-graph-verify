"""The source's full-run directional drift test (Wilcoxon signed-rank), run on two in-memory runs.

``metric_drift`` and ``align_milestone_step`` are verbatim reference-trainer code
(``core/_src_drift.py``). A descriptive read of the full run, as the source's final-drift
view is: it never changes the stage verdict. ``final_weight_entropy``, the fifth source metric,
is not tested: no cgeval backend logs a weight entropy.
"""

import math

from cgeval.core._src_drift import DRIFT_METRICS, MetricDrift, align_milestone_step, metric_drift
from cgeval.core.metrics import MetricName
from cgeval.core.phase_fsm import Phase
from cgeval.core.ports import RunResult

__all__ = ["wilcoxon_drift"]

_MILESTONES: dict[str, Phase] = {
    "memorization_step": Phase.MEMORIZED,
    "grokking_onset_step": Phase.GROKKING,
    "grok_step": Phase.GROKKED,
}
_FINALS: dict[str, MetricName] = {"final_test_loss": MetricName.TEST_LOSS}


def _per_seed(run: RunResult, metric: str, metrics_every: int) -> dict[int, float]:
    """Seed -> the metric's value; a milestone a seed never reached has no entry."""
    seeds = run.metrics.seeds
    if metric in _MILESTONES:
        steps = run.phases[:, _MILESTONES[metric]]
        return {
            seed: float(align_milestone_step(int(step), metrics_every))
            for seed, step in zip(seeds, steps, strict=True)
            if step >= 0
        }
    finals = run.metrics.values[:, -1, _FINALS[metric]]
    return {seed: float(v) for seed, v in zip(seeds, finals, strict=True) if math.isfinite(v)}


def wilcoxon_drift(
    candidate: RunResult, baseline: RunResult, metrics_every: int
) -> dict[str, MetricDrift | str]:
    """Metric -> the source's ``MetricDrift``, or its reason the metric could not be tested."""
    out: dict[str, MetricDrift | str] = {}
    for metric in (m for m in DRIFT_METRICS if m in _MILESTONES or m in _FINALS):
        parent = _per_seed(baseline, metric, metrics_every)
        variant = _per_seed(candidate, metric, metrics_every)
        try:
            out[metric] = metric_drift(metric, parent, variant)
        except ValueError as err:  # the source refuses fewer than 6 paired seeds
            out[metric] = str(err)
    return out
