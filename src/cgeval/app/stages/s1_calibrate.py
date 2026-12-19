"""S1: is the CPU oracle repeatable, and how far apart do two correct runs put the phase onsets?

A global stage. The CPU backend runs the probe seeds twice and the two runs must match bit for
bit. When an ``eager_gpu`` backend is present, the same seeds on it are compared with the CPU run:
the per-seed difference of the grokked onset step gives the Bland-Altman limits that later stages
quote as the noise floor of two correct implementations.
"""

import time
from collections.abc import Sequence

import numpy as np

from cgeval.app.eval_train import TrainContext
from cgeval.app.record import ArtefactKey
from cgeval.app.stages._lanes import reference_on, require_reference_on
from cgeval.core.arithmetic import Device
from cgeval.core.calibration import Calibration
from cgeval.core.errors import DegenerateSeriesError
from cgeval.core.phase_fsm import Phase
from cgeval.core.ports import BackendName, BitwisePair, MemorySink, RunResult, TrainerBackend
from cgeval.core.stats.agreement import LimitsOfAgreement, bland_altman
from cgeval.core.verdicts import Stage, StageVerdict, Verdict

__all__ = ["run_s1"]


def _run(backend: TrainerBackend, seeds: Sequence[int]) -> RunResult:
    return backend.train(seeds, MemorySink())


def _onset_loa(cpu: RunResult, gpu: RunResult) -> tuple[LimitsOfAgreement | None, int]:
    """Limits of agreement of the grokked-onset difference over seeds that grokked on both."""
    both = (cpu.phases[:, Phase.GROKKED] >= 0) & (gpu.phases[:, Phase.GROKKED] >= 0)
    diffs = (gpu.phases[both, Phase.GROKKED] - cpu.phases[both, Phase.GROKKED]).astype(np.float64)
    try:
        return bland_altman(diffs), int(diffs.size)
    except DegenerateSeriesError:
        return None, int(diffs.size)


def _verdict(calibration: Calibration, duration_s: float, reason: str) -> StageVerdict:
    verdict = Verdict.PASS if calibration.cpu_rerun_max_ulp == 0 else Verdict.FAIL
    return StageVerdict(
        stage=Stage.S1_AA_CALIBRATE,
        backend=None,
        verdict=verdict,
        measured={
            "cpu_rerun_max_ulp": float(calibration.cpu_rerun_max_ulp),
            "onset_pairs": float(calibration.n_onset_pairs),
        },
        thresholds={"cpu_rerun_max_ulp": 0.0},
        reason=reason,
        duration_s=duration_s,
    )


def run_s1(ctx: TrainContext, lanes: Sequence[BackendName]) -> list[StageVerdict]:
    """Rerun the CPU oracle, then measure the CPU vs eager GPU onset agreement on probe seeds.

    ``lanes`` is empty (a global stage). A missing CPU backend is a contract error, not a skip.
    """
    started = time.monotonic()
    cpu = ctx.backends[require_reference_on(ctx, Device.CPU)]
    seeds = tuple(ctx.seeds.probe)
    first = _run(cpu, seeds)
    max_ulp = BitwisePair.of(first, _run(cpu, seeds)).compare().max_ulp
    gpu_name = reference_on(ctx, Device.CUDA)
    gpu_backend = None if gpu_name is None else ctx.backends[gpu_name]
    loa, n_pairs = (None, 0) if gpu_backend is None else _onset_loa(first, _run(gpu_backend, seeds))
    calibration = Calibration(
        cpu_rerun_max_ulp=max_ulp,
        aa_onset_loa=loa,
        n_probe_seeds=len(seeds),
        n_onset_pairs=n_pairs,
    )
    ctx.record.put(ArtefactKey.CALIBRATION, calibration)
    reason = f"cpu rerun max ULP {max_ulp}; onset pairs {n_pairs} of {len(seeds)} seeds"
    return [_verdict(calibration, time.monotonic() - started, reason)]
