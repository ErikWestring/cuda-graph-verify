"""Verbatim excerpt of the reference trainer's ``src/grokking/validation/drift.py``.

The source's full-run directional-drift gate: Wilcoxon signed-rank on paired per-seed differences.
Never edit below the first marker; ``tests/contract/test_source_excerpts.py`` pins the code lines.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import wilcoxon


# >>> source src/grokking/validation/drift.py:25-73 @1db9f078
DRIFT_ALPHA = 0.05
# seed_result.json fields compared; steps are FSM milestones, the rest end-of-run values.
DRIFT_METRICS = (
    "memorization_step",
    "grokking_onset_step",
    "grok_step",
    "final_test_loss",
    "final_weight_entropy",
)
# FSM milestone fields. cudagraph/cg_zc latch them per step, cg_vec*/bedrock per
# logging.metrics_every; cross-runtime comparisons align both to that grid first.
MILESTONE_METRICS = frozenset({"memorization_step", "grokking_onset_step", "grok_step"})


def align_milestone_step(step: int, metrics_every: int) -> int:
    """Ceil a milestone step onto the metrics_every grid: the step a per-cadence runtime would log.

    Without it the per-step side reads 0..metrics_every-1 early, a one-sided bias that the
    Wilcoxon drift test flags (long25k 2026-10-06: memorization_step 9+/1-, p=0.018).
    """
    if metrics_every < 1:
        raise ValueError(f"metrics_every must be >= 1, got {metrics_every}")
    return math.ceil(step / metrics_every) * metrics_every


@dataclass(frozen=True)
class MetricDrift:
    metric: str
    n_pairs: int
    n_pos: int
    n_neg: int
    median_diff: float
    p_value: float

    @property
    def is_drift(self) -> bool:
        return self.p_value <= DRIFT_ALPHA


def metric_drift(metric: str, parent: dict[int, float], variant: dict[int, float]) -> MetricDrift:
    """Wilcoxon signed-rank on variant − parent over the seeds both sides have."""
    seeds = sorted(parent.keys() & variant.keys())
    if len(seeds) < 6:
        raise ValueError(f"{metric}: {len(seeds)} paired seeds; Wilcoxon needs >= 6 to reach p <= 0.05")
    diffs = np.array([variant[s] - parent[s] for s in seeds], dtype=np.float64)
    n_pos, n_neg = int((diffs > 0).sum()), int((diffs < 0).sum())
    # All-zero differences = identical runs: no drift by definition (wilcoxon raises on them).
    p_value = 1.0 if n_pos + n_neg == 0 else float(wilcoxon(diffs, zero_method="wilcox").pvalue)
    return MetricDrift(metric, len(seeds), n_pos, n_neg, float(np.median(diffs)), p_value)
# <<< source
