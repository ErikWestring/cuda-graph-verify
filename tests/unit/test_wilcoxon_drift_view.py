import numpy as np

from cgeval.app.stages.wilcoxon_drift_view import wilcoxon_drift
from cgeval.core._src_drift import MetricDrift
from cgeval.core.arithmetic import ArithmeticKey, Device, Impl, MatmulPrecision
from cgeval.core.metrics import MetricName
from cgeval.core.phase_fsm import Phase
from cgeval.core.ports import BackendName, MetricWindow, RunResult

_STEPS = np.arange(10, 101, 10, dtype=np.int64)
_EVERY = 10


def _run(n_seeds: int, loss_shift: float, grok_shift: int) -> RunResult:
    seeds = tuple(range(n_seeds))
    values = np.zeros((n_seeds, _STEPS.size, len(MetricName)), dtype=np.float32)
    values[:, -1, MetricName.TEST_LOSS] = 0.5 + loss_shift + 0.01 * np.arange(n_seeds)
    phases = np.full((n_seeds, len(Phase)), -1, dtype=np.int64)
    phases[:, Phase.MEMORIZED] = 20
    phases[:, Phase.GROKKED] = 80 + grok_shift
    return RunResult(
        backend=BackendName.VECTORIZED,
        key=ArithmeticKey(Impl.FASTMATH, Device.CUDA, MatmulPrecision.FP32),
        spec_digest="d",
        seeds=seeds,
        metrics=MetricWindow(seeds, _STEPS, values),
        final_states={},
        phases=phases,
        wall_s=1.0,
    )


def test_identical_runs_show_no_drift_on_any_tested_metric() -> None:
    out = wilcoxon_drift(_run(8, 0.0, 0), _run(8, 0.0, 0), _EVERY)
    drifts = [r for r in out.values() if isinstance(r, MetricDrift)]
    assert drifts and not any(r.is_drift for r in drifts)


def test_a_consistent_final_loss_shift_on_8_seeds_is_drift() -> None:
    out = wilcoxon_drift(_run(8, 0.1, 0), _run(8, 0.0, 0), _EVERY)
    loss = out["final_test_loss"]
    assert isinstance(loss, MetricDrift) and loss.is_drift and loss.n_pos == 8


def test_a_late_grok_step_is_drift_after_aligning_to_the_logging_grid() -> None:
    out = wilcoxon_drift(_run(8, 0.0, 7), _run(8, 0.0, 0), _EVERY)
    grok = out["grok_step"]
    assert isinstance(grok, MetricDrift) and grok.is_drift and grok.median_diff == 10.0


def test_fewer_than_6_seeds_is_reported_untested_and_unreached_milestones_too() -> None:
    out = wilcoxon_drift(_run(4, 0.1, 0), _run(4, 0.0, 0), _EVERY)
    assert isinstance(out["final_test_loss"], str) and "needs >= 6" in out["final_test_loss"]
    assert isinstance(out["grokking_onset_step"], str)  # no seed reached GROKKING
    assert "final_weight_entropy" not in out
