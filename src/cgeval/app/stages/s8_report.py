"""S8: assemble the results of the run and publish them at ``ArtefactKey.RESULTS``."""

import time
from collections.abc import Sequence

from cgeval.app.eval_train import TrainContext
from cgeval.app.record import ArtefactKey
from cgeval.app.report_builder import build_results
from cgeval.core.ports import BackendName
from cgeval.core.verdicts import Stage, StageVerdict, Verdict

__all__ = ["run_s8"]


def run_s8(ctx: TrainContext, lanes: Sequence[BackendName]) -> list[StageVerdict]:
    """Build ``ResultsV2``; S8 passes when the report exists, lane colours stay with the lanes."""
    started = time.monotonic()
    results = build_results(ctx.spec, ctx.record)
    ctx.record.put(ArtefactKey.RESULTS, results)
    red = results.red_lanes
    reason = f"red trainers: {', '.join(red)}" if red else "no trainer has a FAIL verdict"
    return [
        StageVerdict(
            stage=Stage.S8_REPORT,
            backend=None,
            verdict=Verdict.PASS,
            measured={"n_verdicts": float(len(results.verdicts)), "n_red_lanes": float(len(red))},
            thresholds={},
            reason=reason,
            duration_s=time.monotonic() - started,
        )
    ]
