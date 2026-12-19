from typing import cast

import pytest

from cgeval.adapters.backends.eager import EagerBackend
from cgeval.app import canary, gpu_canary
from cgeval.app.canary import CANARY_SPEC, CanaryStatus, run_all_canaries
from cgeval.app.eval_train import StageEvent
from cgeval.core.numerics.margins import MarginPolicy
from cgeval.core.numerics.op_harness import OpCase
from cgeval.core.planted_bugs import PlantedBug
from cgeval.core.ports import BackendName, MemorySink
from cgeval.core.spec import SeedPlan
from cgeval.core.verdicts import Stage

# The canaries' own spec: the Nanda model for 2 steps (about 4 s on one core for the matrix).
_SPEC = CANARY_SPEC
pytestmark = pytest.mark.timeout(30)


def test_every_runnable_canary_is_killed_at_its_expected_stage() -> None:
    matrix = run_all_canaries(_SPEC)
    assert [r.bug for r in matrix] == list(PlantedBug)
    ran = [r for r in matrix if r.status is not CanaryStatus.NOT_RUN]
    assert {r.bug for r in ran} >= {
        PlantedBug.NOISE_ON_CPU_RERUN,
        PlantedBug.MASK_OFF_BY_ONE,
        PlantedBug.WRONG_BETA2,
    }
    survivors = [(r.bug.name, r.detail) for r in ran if r.status is CanaryStatus.SURVIVED]
    assert not survivors, survivors
    assert all(r.expected is not None and r.expected <= Stage.S4_ONE_STEP_FP64 for r in ran)
    not_run = [r for r in matrix if r.status is CanaryStatus.NOT_RUN]
    assert all(r.detail for r in not_run), "a not-run row must carry its reason"
    runtime = {b for b in PlantedBug if b.fault_plan.runtime is not None}
    assert runtime <= {r.bug for r in not_run}, "a CPU build cannot plant a runtime fault"


def test_an_s2_bug_below_the_vacuous_ratio_survives(monkeypatch: pytest.MonkeyPatch) -> None:
    ratio = MarginPolicy().min_bug_ratio
    effect = {PlantedBug.WRONG_BETA2: ratio / 2, PlantedBug.MASK_OFF_BY_ONE: ratio}

    def _effects(_case: OpCase) -> dict[PlantedBug, float]:
        return effect

    monkeypatch.setattr(canary, "bug_effects", _effects)
    status = {bug: canary.run_canary(bug, _SPEC).status for bug in effect}
    assert status == {
        PlantedBug.WRONG_BETA2: CanaryStatus.SURVIVED,
        PlantedBug.MASK_OFF_BY_ONE: CanaryStatus.KILLED,
    }


def test_the_noisy_rerun_wrapper_delegates_capabilities_and_step_probe() -> None:
    inner = EagerBackend(BackendName.CPU, _SPEC, SeedPlan(probe=range(100, 102)).split)
    noisy = canary._NoisyRerun(inner)
    assert noisy.capabilities() == inner.capabilities()
    state = inner.train((0,), MemorySink()).final_states[0]
    assert float(noisy.step_from(state).loss) == float(inner.step_from(state).loss)


def test_a_cpu_run_reports_the_cuda_canaries_as_not_run_with_the_gpu_command() -> None:
    result = canary.run_canary(PlantedBug.ITEM_IN_WINDOW, _SPEC)
    assert result.status is CanaryStatus.NOT_RUN
    assert "demo-canary --gpu" in result.detail


def test_a_gpu_run_records_what_the_gpu_check_returns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_canary, "kill_item_in_window", lambda: (True, "tripped"))
    result = canary.run_canary(PlantedBug.ITEM_IN_WINDOW, _SPEC, gpu=True)
    assert (result.status, result.detail) == (CanaryStatus.KILLED, "tripped")
    monkeypatch.setattr(gpu_canary, "kill_item_in_window", lambda: (False, "missed"))
    missed = canary.run_canary(PlantedBug.ITEM_IN_WINDOW, _SPEC, gpu=True)
    assert missed.status is CanaryStatus.SURVIVED


def test_the_canary_sink_ignores_stage_events() -> None:
    sink = canary._Sink()
    assert sink.on_event(cast(StageEvent, object())) is None
