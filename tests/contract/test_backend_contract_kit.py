"""The contract kit passes the shipped CPU lane; each planted-broken toy fails its requirement."""

from collections.abc import Sequence
from dataclasses import replace
from typing import cast

import pytest

from cgeval.adapters.backends.eager import EagerBackend
from cgeval.contract import REQUIREMENTS, Outcome, RequirementResult, check_backend
from cgeval.core.arithmetic import Device
from cgeval.core.ports import (
    BackendName,
    Capabilities,
    MemorySink,
    MetricSink,
    Role,
    RunResult,
    StepProbe,
    TrainerBackend,
    TrainState,
)
from cgeval.core.spec import RunSpec
from cgeval.testing import BackendContract

# The kit runs the Nanda model (about 4 s on one CPU core); the default 5 s leaves no room.
pytestmark = pytest.mark.timeout(30)


def _cpu(name: BackendName, spec: RunSpec, split_seed: int) -> TrainerBackend:
    del name
    return EagerBackend(BackendName.CPU, spec, split_seed)


class TestShippedCpuLane(BackendContract):
    """The shipped CPU lane meets every requirement, through the pytest base class."""

    factory = staticmethod(_cpu)


class _Toy:
    """The shipped CPU lane, delegated to; a subclass overrides one method to plant one fault."""

    def __init__(self, spec: RunSpec, split_seed: int) -> None:
        self.inner = EagerBackend(BackendName.CPU, spec, split_seed)
        self.name = self.inner.name

    def capabilities(self) -> Capabilities:
        return self.inner.capabilities()

    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:
        return self.inner.train(seeds, sink)

    def step_from(self, state: TrainState) -> StepProbe:
        return self.inner.step_from(state)


class _StringName(_Toy):
    def __init__(self, spec: RunSpec, split_seed: int) -> None:
        super().__init__(spec, split_seed)
        self.name = cast(BackendName, "cpu")  # the fault under test: a plain string


class _StringRole(_Toy):
    def capabilities(self) -> Capabilities:
        return replace(self.inner.capabilities(), role=cast(Role, "oracle"))


class _TransposedParam(_Toy):
    def step_from(self, state: TrainState) -> StepProbe:
        probe = self.inner.step_from(state)
        key = next(k for k, v in probe.params_after.items() if v.ndim == 2)
        params = {k: (v.T if k == key else v) for k, v in probe.params_after.items()}
        return replace(probe, params_after=params)


class _NoWindows(_Toy):
    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:
        del sink
        return self.inner.train(seeds, MemorySink())


class _LossDrift(_Toy):
    calls = 0

    def step_from(self, state: TrainState) -> StepProbe:
        probe = self.inner.step_from(state)
        self.calls += 1
        return replace(probe, loss=probe.loss + self.calls * 1e-6)


class _WrongWindowSeeds(_Toy):
    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:
        own = MemorySink()
        run = self.inner.train(seeds, own)
        for window in own.windows:
            sink.write(replace(window, seeds=tuple(s + 1 for s in window.seeds)))
        return run


class _ZeroSeeds(_Toy):
    def capabilities(self) -> Capabilities:
        return replace(self.inner.capabilities(), n_seeds_max=0)


class _DropParam(_Toy):
    def step_from(self, state: TrainState) -> StepProbe:
        probe = self.inner.step_from(state)
        key = next(iter(probe.params_after))
        return replace(
            probe, params_after={k: v for k, v in probe.params_after.items() if k != key}
        )


class _DropMoment(_Toy):
    def step_from(self, state: TrainState) -> StepProbe:
        probe = self.inner.step_from(state)
        key = next(iter(probe.m_after))
        return replace(probe, m_after={k: v for k, v in probe.m_after.items() if k != key})


class _Nondeterministic(_Toy):
    calls = 0

    def step_from(self, state: TrainState) -> StepProbe:
        probe = self.inner.step_from(state)
        self.calls += 1
        shifted = {k: v + self.calls * 1e-9 for k, v in probe.params_after.items()}
        return replace(probe, params_after=shifted)


class _WrongDigest(_Toy):
    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:
        return replace(self.inner.train(seeds, sink), spec_digest="not-the-digest")


class _WrongDevice(_Toy):
    def capabilities(self) -> Capabilities:
        caps = self.inner.capabilities()
        return replace(caps, arithmetic=replace(caps.arithmetic, device=Device.CUDA))


class _BadK(_Toy):
    def capabilities(self) -> Capabilities:
        return replace(self.inner.capabilities(), host_sync_every_k=0)


_BROKEN: dict[str, type[_Toy]] = {
    "R1": _StringName,
    "R2": _ZeroSeeds,
    "R2-role": _StringRole,
    "R2-device": _WrongDevice,
    "R3-shape": _TransposedParam,
    "R7": _NoWindows,
    "R7-seeds": _WrongWindowSeeds,
    "R3": _DropParam,
    "R4": _DropMoment,
    "R5": _Nondeterministic,
    "R5-loss": _LossDrift,
    "R8": _WrongDigest,
    "R9": _BadK,
}


def _failed_ids(results: list[RequirementResult]) -> list[str]:
    return [r.id for r in results if r.outcome is Outcome.UNMET]


@pytest.mark.parametrize("rid", sorted(_BROKEN))
def test_planted_fault_fails_exactly_its_requirement(rid: str) -> None:
    toy = _BROKEN[rid]

    def factory(name: BackendName, spec: RunSpec, split_seed: int) -> TrainerBackend:
        del name
        return toy(spec, split_seed)

    results = check_backend(factory)
    want = rid.split("-", maxsplit=1)[0]
    assert _failed_ids(results)[:1] == [want], [(r.id, r.reason) for r in results if r.reason]


def test_a_factory_that_cannot_build_fails_every_requirement() -> None:
    def factory(name: BackendName, spec: RunSpec, split_seed: int) -> TrainerBackend:
        raise RuntimeError("no device")

    results = check_backend(factory)
    assert _failed_ids(results) == [rid for rid, _, _ in REQUIREMENTS]
    assert all("no device" in r.reason for r in results)


def test_only_runs_the_named_requirements() -> None:
    assert [r.id for r in check_backend(_cpu, only=("R1", "R9"))] == ["R1", "R9"]
