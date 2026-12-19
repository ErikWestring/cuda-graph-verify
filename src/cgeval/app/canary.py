"""run_canary / run_all_canaries: the kill matrix of planted bugs.

A canary is killed when its own check is met (S1 FAIL, an op effect of at least min_bug_ratio,
a drift verdict); ``PlantedBug.expected_first_red`` is recorded in the catalogue, never compared.
Bugs the CPU-only build cannot plant (they need a fault-injecting GPU backend) are reported
NOT_RUN with the reason; they are never counted as killed.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import Enum

import numpy as np

from cgeval.app import gpu_canary, vec_canary
from cgeval.app.api import NANDA_SPEC
from cgeval.app.eval_train import StageEvent, TrainContext
from cgeval.app.record import RunRecord
from cgeval.app.registry import build_backend
from cgeval.app.s4_probe import worst_ratio
from cgeval.app.stages.s1_calibrate import run_s1
from cgeval.core.env_rules import EnvPin
from cgeval.core.numerics.margins import MarginPolicy
from cgeval.core.numerics.op_harness import bug_effects, build_op_cases
from cgeval.core.planted_bugs import PlantedBug
from cgeval.core.ports import (
    BackendName,
    Capabilities,
    MetricSink,
    RunResult,
    StepProbe,
    TrainerBackend,
    TrainState,
)
from cgeval.core.spec import RunSpec, SeedPlan
from cgeval.core.verdicts import Stage, Verdict

__all__ = ["CANARY_SPEC", "CanaryResult", "CanaryStatus", "run_all_canaries", "run_canary"]

# The Nanda model itself, for two steps: every canary fires within them.
CANARY_SPEC = replace(
    NANDA_SPEC,
    n_steps=2,
    metrics_every_steps=1,
    flush_every_steps=1,
)


class CanaryStatus(Enum):
    """Whether the expected stage caught the planted bug."""

    KILLED = "killed"
    SURVIVED = "survived"
    NOT_RUN = "not_run"


@dataclass(frozen=True)
class CanaryResult:
    """One row of the kill matrix."""

    bug: PlantedBug
    expected: Stage
    status: CanaryStatus
    detail: str


class _Sink:
    def on_event(self, event: StageEvent) -> None:
        pass


class _NoisyRerun:
    """A CPU backend whose second run differs in the last bit: the NOISE_ON_CPU_RERUN fault."""

    def __init__(self, inner: TrainerBackend) -> None:
        self._inner = inner
        self.name = inner.name
        self._calls = 0

    def capabilities(self) -> Capabilities:
        return self._inner.capabilities()

    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:
        result = self._inner.train(seeds, sink)
        self._calls += 1
        if self._calls % 2 == 1:
            return result
        values = np.nextafter(result.metrics.values, np.float32(np.inf))
        return replace(result, metrics=replace(result.metrics, values=values))

    def step_from(self, state: TrainState) -> StepProbe:
        return self._inner.step_from(state)


def _status(bug: PlantedBug, killed: bool, detail: str) -> CanaryResult:
    status = CanaryStatus.KILLED if killed else CanaryStatus.SURVIVED
    return CanaryResult(bug, bug.expected_first_red, status, detail)


def _not_run(bug: PlantedBug, why: str) -> CanaryResult:
    return CanaryResult(bug, bug.expected_first_red, CanaryStatus.NOT_RUN, why)


def _s1_noise(spec: RunSpec) -> CanaryResult:
    seeds = SeedPlan(probe=range(100, 102))
    cpu = _NoisyRerun(build_backend(BackendName.CPU, spec, seeds.split))
    ctx = TrainContext(
        spec=spec,
        seeds=seeds,
        backends={BackendName.CPU: cpu},
        record=RunRecord(),
        progress=_Sink(),
        persist=lambda record: None,
        env_pin=EnvPin(torch_version="0", driver_major_min=0),
        clocks_locked=False,
    )
    (verdict,) = run_s1(ctx, ())
    return _status(PlantedBug.NOISE_ON_CPU_RERUN, verdict.verdict is Verdict.FAIL, verdict.reason)


def _s2_bugs(spec: RunSpec) -> list[CanaryResult]:
    """Killed only at the effect S2 calls caught: an effect under min_bug_ratio is VACUOUS."""
    policy = MarginPolicy()
    effects: dict[PlantedBug, float] = {}
    for case in build_op_cases(spec.model, spec.optim, policy):
        for bug, effect in bug_effects(case).items():
            effects[bug] = max(effects.get(bug, 0.0), effect)
    return [
        _status(
            bug,
            effect >= policy.min_bug_ratio,
            f"largest effect {effect:.1f} x the op margin (kill at {policy.min_bug_ratio:g})",
        )
        for bug, effect in effects.items()
    ]


def _s4_lr(spec: RunSpec) -> CanaryResult:
    """The lr a trainer hands its optimizer is 10% high: every op is right, so only S4 sees it."""
    ratio = worst_ratio(spec, "lr", 0.1, SeedPlan(probe=range(100, 101)))
    return _status(
        PlantedBug.LR_OFF_BY_10PCT, ratio > 1, f"S4 worst error/bound {ratio:.1f} (fails above 1)"
    )


def _gpu_canary(bug: PlantedBug) -> CanaryResult:
    killer = {
        PlantedBug.SINGLE_ASYNC_BUFFER: gpu_canary.kill_async_buffer,
        PlantedBug.STALE_INPUT_POINTER: gpu_canary.kill_stale_pointer,
        PlantedBug.CAPTURE_TIME_CONSTANT_LR: gpu_canary.kill_constant_lr,
        PlantedBug.ITEM_IN_WINDOW: gpu_canary.kill_item_in_window,
        **vec_canary.KILLERS,
    }[bug]
    killed, detail = killer()
    return _status(bug, killed, detail)


def run_canary(bug: PlantedBug, spec: RunSpec, gpu: bool = False) -> CanaryResult:
    """Run one canary; ``spec`` is the spec the CPU canaries train on (usually ``CANARY_SPEC``)."""
    if bug in _GPU_BUGS:
        if gpu:
            return _gpu_canary(bug)
        return _not_run(bug, "needs a GPU: run `cgeval demo-canary --gpu` on a CUDA machine")
    if bug is PlantedBug.NOISE_ON_CPU_RERUN:
        return _s1_noise(spec)
    if bug in _S2_BUGS:
        return next(r for r in _s2_bugs(spec) if r.bug is bug)
    if bug is PlantedBug.LR_OFF_BY_10PCT:
        return _s4_lr(spec)
    raise ValueError(f"no canary for planted bug {bug.value!r}")


_GPU_BUGS = frozenset(
    {
        PlantedBug.SINGLE_ASYNC_BUFFER,
        PlantedBug.STALE_INPUT_POINTER,
        PlantedBug.CAPTURE_TIME_CONSTANT_LR,
        PlantedBug.ITEM_IN_WINDOW,
        *vec_canary.KILLERS,
    }
)
_S2_BUGS = frozenset(
    b for b in PlantedBug if b.expected_first_red is Stage.S2_PER_OP and b not in vec_canary.KILLERS
)


def run_all_canaries(spec: RunSpec, gpu: bool = False) -> list[CanaryResult]:
    """Every planted bug in ``PlantedBug`` order; ``gpu`` also runs the CUDA canaries."""
    return [run_canary(bug, spec, gpu) for bug in PlantedBug]
