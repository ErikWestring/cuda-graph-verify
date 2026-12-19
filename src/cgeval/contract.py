"""The backend contract: nine numbered requirements any ``TrainerBackend`` must meet.

``check_backend(factory, device=...)`` builds the backend on the Nanda model for 5 steps, runs
each requirement and returns one ``RequirementResult`` per requirement. It needs no GPU unless the
backend runs on one. A requirement that raises is a FAIL carrying the error, never a crash of
the kit.

R1  the backend is built from (name, spec, split_seed) and carries a valid ``BackendName``
R2  ``capabilities()`` is consistent: a Role, the asked device, n_seeds_max >= 1, a valid k
R3  a step's parameters have the keys, shapes and dtypes of the oracle model
R4  the AdamW moments exist for every parameter, with the parameter's shape
R5  ``step_from`` is deterministic: the same state twice gives bitwise equal results
R6  ``step_from`` stays within the S4 float64 margin (the S4 stage itself runs)
R7  ``train`` streams MetricWindows for exactly the requested seeds
R8  ``RunResult`` backend, seeds, key and spec digest match the request
R9  ``host_sync_every_k`` is a valid declaration (the sync itself runs only on a GPU)
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from typing import cast

import torch

from cgeval.app.api import NANDA_SPEC
from cgeval.app.eval_train import StageEvent, TrainContext
from cgeval.app.record import RunRecord
from cgeval.app.registry import build_backend, build_fp64_reference
from cgeval.app.stages.s4_one_step import run_s4
from cgeval.core.arithmetic import Device
from cgeval.core.env_rules import EnvPin
from cgeval.core.oracle_model import make_oracle
from cgeval.core.ports import (
    BackendName,
    MemorySink,
    Role,
    StepProbe,
    TrainerBackend,
    TrainState,
)
from cgeval.core.spec import RunSpec, SeedPlan
from cgeval.core.step_repeat import first_difference, snapshot
from cgeval.core.verdicts import Verdict

__all__ = [
    "CONTRACT_SPEC",
    "REQUIREMENTS",
    "BackendFactory",
    "Outcome",
    "RequirementResult",
    "check_backend",
]

type BackendFactory = Callable[[BackendName, RunSpec, int], TrainerBackend]

# The Nanda model for five steps: short enough for a CPU, the same model every result uses.
CONTRACT_SPEC = replace(NANDA_SPEC, n_steps=5, metrics_every_steps=5, flush_every_steps=5)
_SEEDS = SeedPlan(probe=range(100, 101))
_TRAIN_SEEDS = (100,)
_NAME = BackendName("backend_under_check")


class Outcome(Enum):
    """How one requirement ended."""

    MET = "met"
    UNMET = "unmet"


@dataclass(frozen=True)
class RequirementResult:
    """One requirement's id, its one-line text, how it ended and why it failed."""

    id: str
    text: str
    outcome: Outcome
    reason: str


class _Silent:
    def on_event(self, event: StageEvent) -> None:
        del event


@dataclass(frozen=True)
class _Subject:
    backend: TrainerBackend
    device: Device
    spec: RunSpec


def _oracle_state(spec: RunSpec, seed: int) -> TrainState:
    model = make_oracle(spec.model, seed)
    params = {k: p.detach().clone() for k, p in model.named_parameters()}
    zeros = {k: torch.zeros_like(p) for k, p in params.items()}
    return TrainState(params, zeros, {k: z.clone() for k, z in zeros.items()}, 0)


def _probe(s: _Subject) -> tuple[TrainState, StepProbe]:
    state = _oracle_state(s.spec, _TRAIN_SEEDS[0])
    return state, s.backend.step_from(state)


def _r1(s: _Subject) -> str:
    name = cast("object", s.backend.name)  # a user backend may break its annotation
    if not isinstance(name, BackendName):
        return f"backend.name is {type(name).__name__}, not a BackendName"
    return ""


def _r2(s: _Subject) -> str:
    caps = s.backend.capabilities()
    role = cast("object", caps.role)
    if not isinstance(role, Role):
        return f"role {role!r} is not a Role"
    if caps.arithmetic.device is not s.device:
        return f"arithmetic.device is {caps.arithmetic.device.value}, asked for {s.device.value}"
    if caps.n_seeds_max < 1:
        return f"n_seeds_max is {caps.n_seeds_max}, must be >= 1"
    return ""


def _r3(s: _Subject) -> str:
    state, probe = _probe(s)
    if set(probe.params_after) != set(state.params):
        diff = sorted(set(probe.params_after) ^ set(state.params))
        return f"parameter keys differ from the oracle model: {diff[:4]}"
    for name, want in state.params.items():
        got = probe.params_after[name]
        if got.shape != want.shape or got.dtype != want.dtype:
            have = f"{tuple(got.shape)} {got.dtype}"
            return f"{name}: {have}, oracle has {tuple(want.shape)} {want.dtype}"
    return ""


def _r4(s: _Subject) -> str:
    state, probe = _probe(s)
    for label, moments in (("m_after", probe.m_after), ("v_after", probe.v_after)):
        for name, want in state.params.items():
            if name not in moments or moments[name].shape != want.shape:
                return f"{label} lacks {name} or has the wrong shape"
    return ""


def _r5(s: _Subject) -> str:
    state = _oracle_state(s.spec, _TRAIN_SEEDS[0])
    first = snapshot(s.backend.step_from(state))
    differs = first_difference(first, s.backend.step_from(state))
    return f"{differs} differs between two steps from the same state" if differs else ""


def _r6(s: _Subject) -> str:
    reference = build_backend(BackendName.CPU, s.spec, _SEEDS.split)
    ctx = TrainContext(
        spec=s.spec,
        seeds=_SEEDS,
        backends={BackendName.CPU: reference, _NAME: s.backend},
        record=RunRecord(),
        progress=_Silent(),
        persist=lambda record: None,
        env_pin=EnvPin(torch_version="", driver_major_min=0),
        clocks_locked=False,
        step_reference=build_fp64_reference(s.spec, _SEEDS.split),
    )
    (verdict,) = run_s4(ctx, (_NAME,))
    return "" if verdict.verdict is Verdict.PASS else verdict.reason


def _r7(s: _Subject) -> str:
    sink = MemorySink()
    s.backend.train(_TRAIN_SEEDS, sink)
    if not sink.windows:
        return "train() wrote no MetricWindow to the sink"
    for window in sink.windows:
        if window.seeds != _TRAIN_SEEDS:
            return f"a window carries seeds {window.seeds}, asked for {_TRAIN_SEEDS}"
    return ""


def _r8(s: _Subject) -> str:
    result = s.backend.train(_TRAIN_SEEDS, MemorySink())
    caps = s.backend.capabilities()
    checks = (
        (result.backend == s.backend.name, "RunResult.backend is not the backend's name"),
        (result.seeds == _TRAIN_SEEDS, f"RunResult.seeds is {result.seeds}"),
        (result.key == caps.arithmetic, "RunResult.key differs from capabilities().arithmetic"),
        (result.spec_digest == s.spec.digest(), "RunResult.spec_digest is not the spec's digest"),
    )
    return next((why for ok, why in checks if not ok), "")


def _r9(s: _Subject) -> str:
    k = s.backend.capabilities().host_sync_every_k
    return "" if k is None or k >= 1 else f"host_sync_every_k is {k}, must be None or >= 1"


type _Check = Callable[[_Subject], str]

REQUIREMENTS: tuple[tuple[str, str, _Check], ...] = (
    ("R1", "the backend carries a valid BackendName", _r1),
    ("R2", "capabilities() is consistent (role, device, n_seeds_max)", _r2),
    ("R3", "step parameters match the oracle model's keys, shapes and dtypes", _r3),
    ("R4", "AdamW moments exist for every parameter", _r4),
    ("R5", "step_from is deterministic (bitwise equal twice)", _r5),
    ("R6", "step_from is within the S4 float64 margin", _r6),
    ("R7", "train() streams MetricWindows for the requested seeds", _r7),
    ("R8", "RunResult backend, seeds, key and spec digest match", _r8),
    ("R9", "host_sync_every_k is a valid declaration", _r9),
)


def _run(requirement: tuple[str, str, _Check], subject: _Subject) -> RequirementResult:
    rid, text, check = requirement
    try:
        reason = check(subject)
    except Exception as err:  # user code is the boundary: any error is a failed requirement
        reason = f"{type(err).__name__}: {err}"
    return RequirementResult(rid, text, Outcome.UNMET if reason else Outcome.MET, reason)


def check_backend(
    factory: BackendFactory, *, device: Device = Device.CPU, only: Sequence[str] = ()
) -> list[RequirementResult]:
    """Build ``factory`` on ``CONTRACT_SPEC``; run its requirements (all, or the ids in ``only``).

    A factory that cannot build fails every requirement with the build error.
    """
    chosen = [r for r in REQUIREMENTS if not only or r[0] in only]
    try:
        backend = factory(_NAME, CONTRACT_SPEC, _SEEDS.split)
    except Exception as err:  # the factory is user code
        reason = f"the factory raised {type(err).__name__}: {err}"
        return [RequirementResult(rid, text, Outcome.UNMET, reason) for rid, text, _ in chosen]
    subject = _Subject(backend, device, CONTRACT_SPEC)
    return [_run(r, subject) for r in chosen]
