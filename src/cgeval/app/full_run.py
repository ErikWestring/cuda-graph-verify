"""Full-run comparison of a trainer against a baseline trainer, for a person to judge (ADR-0021).

A full run gets no pass or fail: the comparison reports numbers only. A trainer with the same
arithmetic key as the baseline reports the max ULP between the two runs. Any other trainer reports
the source's final-scalar read of ``test_loss``, ``test_acc`` and the weight norm, paired by seed,
the source's Wilcoxon read, and the baseline's seed spread as a ruler. Train loss is never
compared.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from cgeval.app.stages.final_drift_view import final_drift_summary, final_spread
from cgeval.app.stages.phase_read import read_phases
from cgeval.app.stages.wilcoxon_drift_view import wilcoxon_drift
from cgeval.core._src_drift import MetricDrift
from cgeval.core.errors import NonFiniteSeriesError
from cgeval.core.ports import (
    BackendName,
    BitwisePair,
    MemorySink,
    RunResult,
    TrainerBackend,
)

__all__ = ["COMPARED_METRICS", "FullRunComparison", "compare_full_run"]

COMPARED_METRICS: tuple[str, ...] = ("test_loss", "test_acc", "weight_norm")


@dataclass(frozen=True)
class FullRunComparison:
    """What one trainer's full run looks like beside the baseline's."""

    trainer: BackendName
    summary: str
    measured: dict[str, float]


def _wilcoxon_text(metric: str, read: MetricDrift | str) -> str:
    if isinstance(read, str):
        return f"{metric} untested"
    return f"{metric} p={read.p_value:.3g}"


def _ruler_text(
    metric: str,
    lane: BackendName,
    lane_spread: tuple[float, float, float],
    baseline: BackendName,
    ruler: tuple[float, float, float],
) -> str:
    """``"test_acc: cudagraph median 0.998, eager_gpu seeds 0.991 to 1"``."""
    lo, _, hi = ruler
    median = lane_spread[1]
    seeds = f"{baseline.value} seeds {lo:.3g} to {hi:.3g}"
    return f"{metric}: {lane.value} median {median:.3g}, {seeds}"


def _scalars(runs: tuple[RunResult, RunResult], metrics_every_steps: int) -> FullRunComparison:
    cand, base = runs
    lane, baseline = cand.backend, base.backend
    try:
        final = final_drift_summary(cand, base)
    except NonFiniteSeriesError as err:
        return FullRunComparison(lane, f"diverged: {err}", {})
    wilcoxon = wilcoxon_drift(cand, base, metrics_every_steps)
    lane_spread = final_spread(cand, COMPARED_METRICS)
    ruler = final_spread(base, COMPARED_METRICS)
    means = {m: float(final[m]["mean_diff"]) for m in COMPARED_METRICS}
    summary = (
        f"final mean difference vs {baseline.value}: "
        + ", ".join(f"{m} {d:+.3g}" for m, d in means.items())
        + "; Wilcoxon: "
        + ", ".join(_wilcoxon_text(m, r) for m, r in wilcoxon.items())
        + "; ruler: "
        + ", ".join(_ruler_text(m, lane, lane_spread[m], baseline, ruler[m]) for m in ruler)
        + f"; {read_phases(lane.value, cand)[0]}; {read_phases(baseline.value, base)[0]}"
        + "; the call is yours"
    )
    measured = {f"mean_diff_{m}": d for m, d in means.items()}
    for m, (lo, _, hi) in ruler.items():
        measured |= {f"baseline_min_{m}": lo, f"baseline_max_{m}": hi}
        measured[f"lane_median_{m}"] = lane_spread[m][1]
    return FullRunComparison(lane, summary, measured)


def compare_full_run(
    trainer: TrainerBackend,
    baseline: TrainerBackend,
    seeds: Sequence[int],
    metrics_every_steps: int,
) -> FullRunComparison:
    """Train both over the whole run with the same seeds and describe the difference."""
    cand = trainer.train(tuple(seeds), MemorySink())
    base = baseline.train(tuple(seeds), MemorySink())
    if trainer.capabilities().arithmetic != baseline.capabilities().arithmetic:
        return _scalars((cand, base), metrics_every_steps)
    ulp = BitwisePair.of(cand, base).compare().max_ulp
    summary = f"same-key full run vs {base.backend.value}: max ULP {ulp}"
    return FullRunComparison(cand.backend, summary, {"max_ulp": ulp})
