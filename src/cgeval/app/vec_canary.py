"""The kill checks of the canary vectorized trainer's faults.

Each check runs the canary trainer (``VectorizedCanaryBackend``) on 3 seeds for ``GPU_SPEC``'s 10
steps, with and without one planted fault. A fault is killed when its own graded check is red while
the clean pair (two ``fault=None`` runs) is bit-identical. The checks are the S3 bitwise comparison
(``BitwisePair``), the host-sync guard, and the S2 per-op effect for the arithmetic fault. A fault
no check can see is reported as survived by the same functions. Needs a CUDA device.
"""

from collections.abc import Callable
from itertools import pairwise

import torch

from cgeval.app.gpu_canary import GPU_SPEC
from cgeval.app.vec_canary_backend import VectorizedCanaryBackend
from cgeval.app.vec_canary_faults import (
    NEAR_THRESHOLD_MARGINS,
    FaultState,
    near_threshold_delta,
    near_threshold_effect,
)
from cgeval.core.errors import HostSyncError
from cgeval.core.numerics.margins import MarginPolicy
from cgeval.core.planted_bugs import PlantedBug, VecFault
from cgeval.core.ports import BackendName, BitwisePair, MemorySink, RunResult

__all__ = ["KILLERS", "run_canary_trainer"]

_SEEDS = [0, 1, 2]
_SPLIT_SEED = 500
_NEAR_RATIOS = (0.5, 2.0, NEAR_THRESHOLD_MARGINS, 20.0)

type _Killer = Callable[[], tuple[bool, str]]


def run_canary_trainer(fault: VecFault | None) -> tuple[RunResult, FaultState]:
    """One run of the canary trainer with ``fault``; the run and what the faults kept."""
    backend = VectorizedCanaryBackend(BackendName.VECTORIZED, GPU_SPEC, _SPLIT_SEED, fault)
    result = backend.train(_SEEDS, MemorySink())
    return result, backend.fault_state


def _run(fault: VecFault | None) -> RunResult:
    return run_canary_trainer(fault)[0]


def _ulp(a: RunResult, b: RunResult) -> int:
    return BitwisePair.of(a, b).compare().max_ulp


def _seed_equal(a: RunResult, b: RunResult, seed: int) -> bool:
    left, right = a.final_states[seed].params, b.final_states[seed].params
    return all(torch.equal(left[k], right[k]) for k in left)


def _bitwise_kill(fault: VecFault) -> tuple[bool, str]:
    """Red against the unfaulted canary trainer while two unfaulted runs agree bit for bit."""
    clean = _run(None)
    clean_ulp, faulty_ulp = _ulp(clean, _run(None)), _ulp(clean, _run(fault))
    detail = f"S3 bitwise vs fault=None: clean pair {clean_ulp} ulp, faulted {faulty_ulp} ulp"
    return clean_ulp == 0 and faulty_ulp > 0, detail


def _one_seed_kill(fault: VecFault) -> tuple[bool, str]:
    """Red against the unfaulted canary trainer for seed 0 only; the other seeds stay bit-equal."""
    clean, leaky = _run(None), _run(fault)
    hit = [s for s in _SEEDS if not _seed_equal(clean, leaky, s)]
    detail = (
        f"S3 bitwise vs fault=None, per seed: seeds changed {hit} of {_SEEDS}, "
        f"{_ulp(clean, leaky)} ulp"
    )
    return hit == [_SEEDS[0]], detail


def _lr_kill() -> tuple[bool, str]:
    scheduled, frozen = _run(VecFault.SCHEDULED_LR_CONTROL), _run(VecFault.FROZEN_LR)
    schedule_ulp, control_ulp = _ulp(scheduled, frozen), _ulp(_run(None), frozen)
    detail = (
        f"S3 bitwise: scheduled-lr vs frozen {schedule_ulp} ulp, "
        f"constant-lr run vs frozen {control_ulp} ulp"
    )
    return schedule_ulp > 0 and control_ulp == 0, detail


def _flag_kill(fault: VecFault) -> tuple[bool, str]:
    """Like ``_bitwise_kill``, plus the distance to the ``tf32_on`` run (0 = same effect)."""
    killed, detail = _bitwise_kill(fault)
    same = _ulp(_run(VecFault.TF32_ON), _run(fault))
    return killed, f"{detail}; vs the tf32_on run {same} ulp"


def _stale_kill() -> tuple[bool, str]:
    correct, stale = _run(VecFault.LOAD_IN_PLACE_CONTROL), _run(VecFault.STALE_INPUT_POINTER)
    stale_ulp, control_ulp = _ulp(correct, stale), _ulp(_run(None), stale)
    detail = (
        f"S3 bitwise: in-place load vs stale {stale_ulp} ulp, untouched vs stale {control_ulp} ulp"
    )
    return stale_ulp > 0 and control_ulp == 0, detail


def _sync_kill() -> tuple[bool, str]:
    _run(None)  # the replay window runs under the sync guard; a clean window passes
    try:
        _run(VecFault.HOST_SYNC_IN_WINDOW)
    except HostSyncError as exc:
        return True, f"clean window passes, planted .item() raises HostSyncError: {str(exc)[:50]}"
    return False, "the planted .item() in the replay window went unnoticed"


def _rng_kill() -> tuple[bool, str]:
    baked, safe = (
        run_canary_trainer(VecFault.RNG_BAKED)[1],
        run_canary_trainer(VecFault.GRAPH_SAFE_RNG_CONTROL)[1],
    )

    def distinct(fs: FaultState) -> int:
        return sum(not torch.equal(a, b) for a, b in pairwise(fs.noise_log))

    baked_changes, safe_changes = distinct(baked), distinct(safe)
    detail = (
        f"noise drawn per replay changed {baked_changes} of {len(baked.noise_log) - 1} times "
        f"(graph-safe generator: {safe_changes} of {len(safe.noise_log) - 1})"
    )
    return baked_changes == 0 and safe_changes == len(safe.noise_log) - 1, detail


def _near_kill() -> tuple[bool, str]:
    """Graded by S3 alone; the S2 effect is reported, not required."""
    killed, detail = _bitwise_kill(VecFault.NEAR_THRESHOLD_MATH)
    policy = MarginPolicy()
    effects = {
        k: near_threshold_effect(GPU_SPEC, near_threshold_delta(GPU_SPEC, k)) for k in _NEAR_RATIOS
    }
    shown = ", ".join(f"{k:g}->{e:.1f}" for k, e in effects.items())
    seen = [f"{k:g}x" for k, e in effects.items() if e >= policy.min_bug_ratio]
    s2 = f"seen at {', '.join(seen)}" if seen else "never seen"
    return (
        killed,
        f"{detail}; S2 AdamW effect, planted->measured x margin: {shown}; {s2} "
        f"(kill {policy.min_bug_ratio:g})",
    )


def _bitwise(fault: VecFault) -> _Killer:
    return lambda: _bitwise_kill(fault)


KILLERS: dict[PlantedBug, _Killer] = {
    PlantedBug.VEC_GRADS_NOT_RESET: _bitwise(VecFault.GRADS_NOT_RESET),
    PlantedBug.VEC_CROSS_SEED_LEAK: lambda: _one_seed_kill(VecFault.CROSS_SEED_LEAK),
    PlantedBug.VEC_LABEL_MISALIGNED: lambda: _bitwise_kill(VecFault.LABEL_MISALIGNED),
    PlantedBug.VEC_BIT_FLIP: lambda: _one_seed_kill(VecFault.BIT_FLIP),
    PlantedBug.VEC_FROZEN_LR: _lr_kill,
    PlantedBug.VEC_STALE_INPUT_POINTER: _stale_kill,
    PlantedBug.VEC_HOST_SYNC_IN_WINDOW: _sync_kill,
    PlantedBug.VEC_RNG_BAKED: _rng_kill,
    PlantedBug.VEC_TF32_ON: lambda: _flag_kill(VecFault.TF32_ON),
    PlantedBug.VEC_TF32_MATMUL_AND_CUDNN: lambda: _flag_kill(VecFault.TF32_MATMUL_AND_CUDNN),
    PlantedBug.VEC_BF16_AUTOCAST: _bitwise(VecFault.BF16_AUTOCAST),
    PlantedBug.VEC_FP16_AUTOCAST: _bitwise(VecFault.FP16_AUTOCAST),
    PlantedBug.VEC_FASTMATH_MATMUL: lambda: _flag_kill(VecFault.FASTMATH_MATMUL),
    PlantedBug.VEC_NEAR_THRESHOLD_MATH: _near_kill,
}
