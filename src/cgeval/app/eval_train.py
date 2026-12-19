"""EvalTrain, TrainContext, StageEvent, ProgressSink: the stage order, the lanes and the abort rule.

The train owns the order of operations and nothing else. Per stage it asks ``lane_rule`` what each
backend does, calls the stage function once per open lane (so a ``BackendError`` names its lane),
appends the verdicts, emits one event per verdict and hands the record to ``persist``.
"""

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from cgeval.app.record import RunRecord
from cgeval.core.env_rules import EnvPin
from cgeval.core.errors import BackendError, MarginInputError
from cgeval.core.perf import ClockProbe
from cgeval.core.ports import BackendName, Role, StepProbe, TrainerBackend, TrainState
from cgeval.core.spec import RunSpec, SeedPlan
from cgeval.core.verdicts import (
    GLOBAL_STAGES,
    LaneAction,
    Stage,
    StageVerdict,
    Verdict,
    lane_rule,
)

__all__ = ["EvalTrain", "ProgressSink", "StageEvent", "StageFn", "TrainContext"]


@dataclass(frozen=True)
class StageEvent:
    """One line of progress: what was compared, what was measured, and the verdict."""

    stage: Stage
    backend: BackendName | None
    compared: str
    measured: float | None
    threshold: float | None
    verdict: Verdict
    duration_s: float


class ProgressSink(Protocol):
    """Receives one event per verdict; the CLI prints them, tests record them."""

    def on_event(self, event: StageEvent) -> None:
        """Handle one event."""
        ...


class StepReference(Protocol):
    """A float64 stepper the S4 arbiter grades against; built by the composition root."""

    def step_from(self, state: TrainState) -> StepProbe:
        """Run one step from ``state`` in float64."""
        ...


@dataclass(frozen=True)
class TrainContext:
    """Everything a stage function needs, in one argument."""

    spec: RunSpec
    seeds: SeedPlan
    backends: Mapping[BackendName, TrainerBackend]
    record: RunRecord
    progress: ProgressSink
    persist: Callable[[RunRecord], None]
    env_pin: EnvPin
    clocks_locked: bool
    step_reference: StepReference | None = None
    clocks: ClockProbe | None = None


type StageFn = Callable[[TrainContext, Sequence[BackendName]], list[StageVerdict]]


def _event(v: StageVerdict) -> StageEvent:
    key = next(iter(v.measured), None)
    return StageEvent(
        stage=v.stage,
        backend=v.backend,
        compared=v.reason,
        measured=None if key is None else v.measured[key],
        threshold=v.thresholds.get(key) if key is not None else None,
        verdict=v.verdict,
        duration_s=v.duration_s,
    )


_S0_RED = "S0_PREFLIGHT failed: no stage trains on a machine that did not pass preflight"


def _placeholder(
    stage: Stage, backend: BackendName | None, verdict: Verdict, reason: str
) -> StageVerdict:
    return StageVerdict(
        stage=stage,
        backend=backend,
        verdict=verdict,
        measured={},
        thresholds={},
        reason=reason,
        duration_s=0.0,
    )


class EvalTrain:
    """Runs the stages in order over every backend of the context."""

    def __init__(
        self,
        stages: Sequence[tuple[Stage, StageFn]],
        ctx: TrainContext,
        reused: Mapping[tuple[Stage, BackendName | None], StageVerdict] | None = None,
    ) -> None:
        """Take the stage list (sorted by stage), the shared context and the verdicts to keep.

        A (stage, lane) found in ``reused`` is emitted as is and its stage function never runs.
        """
        self._reused = {} if reused is None else dict(reused)
        ordered = [s for s, _ in stages]
        if ordered != sorted(ordered) or len(set(ordered)) != len(ordered):
            raise ValueError(f"stages must be unique and in Stage order, got {ordered}")
        self._stages = tuple(stages)
        self._ctx = ctx

    def run(self) -> RunRecord:
        """Run every stage; the record is persisted after each one.

        A ``BackendError`` is a FAIL for its lane. Any other error propagates after the record
        so far has been persisted.
        """
        for stage, fn in self._stages:
            try:
                self._run_stage(stage, fn)
            finally:
                self._ctx.persist(self._ctx.record)
        return self._ctx.record

    def _role(self, name: BackendName) -> Role:
        return self._ctx.backends[name].capabilities().role

    def _reference_verdicts(self) -> list[StageVerdict]:
        record = self._ctx.record
        refs = [n for n in self._ctx.backends if self._role(n) is Role.REFERENCE]
        return [v for n in refs for v in record.verdicts_for(n)]

    def _preflight_failed(self, stage: Stage) -> bool:
        """True when S0 failed and ``stage`` would train: a red preflight never starts GPU work."""
        if stage in (Stage.S0_PREFLIGHT, Stage.S8_REPORT):
            return False
        s0 = self._ctx.record.verdicts_for(None, Stage.S0_PREFLIGHT)
        return any(v.verdict is Verdict.FAIL for v in s0)

    def _run_stage(self, stage: Stage, fn: StageFn) -> None:
        if stage in GLOBAL_STAGES:
            if self._preflight_failed(stage):
                self._emit([_placeholder(stage, None, Verdict.SKIPPED_UPSTREAM_RED, _S0_RED)])
                return
            kept = self._reused.get((stage, None))
            self._emit([kept] if kept is not None else fn(self._ctx, ()))
            return
        for name in self._ctx.backends:
            self._emit(self._lane(stage, fn, name))

    def _lane(self, stage: Stage, fn: StageFn, name: BackendName) -> list[StageVerdict]:
        if (kept := self._reused.get((stage, name))) is not None:
            return [kept]
        role = self._role(name)
        run_level_fails = tuple(
            v for v in self._ctx.record.verdicts_for(None) if v.verdict is Verdict.FAIL
        )
        own = (*self._ctx.record.verdicts_for(name), *run_level_fails)
        action = lane_rule(stage, role, own, self._reference_verdicts())
        if action is LaneAction.NOT_APPLICABLE:
            return [
                _placeholder(stage, name, Verdict.NOT_APPLICABLE, f"{role.name} skips {stage.name}")
            ]
        if action is LaneAction.SKIP_UPSTREAM_RED:
            return [
                _placeholder(stage, name, Verdict.SKIPPED_UPSTREAM_RED, "an earlier stage is red")
            ]
        started = time.monotonic()
        try:
            return fn(self._ctx, (name,))
        except (BackendError, MarginInputError) as err:  # a NaN/Inf lane is a FAIL, not a crash
            reason = f"{type(err).__name__}: {err}"
            elapsed = time.monotonic() - started
            return [
                _placeholder(stage, name, Verdict.FAIL, reason).model_copy(
                    update={"duration_s": elapsed}
                )
            ]

    def _emit(self, verdicts: Sequence[StageVerdict]) -> None:
        for v in verdicts:
            self._ctx.record.add(v)
            self._ctx.progress.on_event(_event(v))
