"""Refusals of malformed input at five public boundaries, each fed a real value that is wrong."""

from dataclasses import replace
from functools import cache

import numpy as np
import pynvml
import pytest
import torch

from cgeval.adapters.backends.eager import EagerBackend
from cgeval.adapters.clocks import GpuSampler
from cgeval.adapters.source_config import ExperimentConfig
from cgeval.app.stages.final_drift_view import final_drift_summary
from cgeval.app.stages.leakage_view import lane_leakage
from cgeval.core.errors import (
    CrossArithmeticError,
    EnvProbeError,
    MarginInputError,
    SpecError,
)
from cgeval.core.numerics.ulp import ulp_distance
from cgeval.core.ports import BackendName, BitwisePair, MemorySink, MetricWindow, RunResult
from cgeval.core.spec import OptimSpec, RunSpec
from cgeval.core.task import make_split
from tiny_model import TINY_MODEL

_OPTIM = OptimSpec(lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=1.0)
_SPEC = RunSpec(TINY_MODEL, _OPTIM, 0.3, 10, 5, 5)


@cache
def _run(seed: int) -> RunResult:
    return EagerBackend(BackendName.CPU, _SPEC, 500).train((seed,), MemorySink())


def test_ulp_distance_refuses_arrays_of_different_shapes() -> None:
    with pytest.raises(MarginInputError, match="shape mismatch"):
        _ = ulp_distance(np.zeros(3, np.float32), np.zeros(4, np.float32))


def test_a_split_of_a_composite_modulus_is_refused() -> None:
    with pytest.raises(SpecError):
        _ = make_split(1, 0.3, 0)


def test_final_drift_over_different_seeds_is_refused() -> None:
    with pytest.raises(ValueError, match="same seeds"):
        _ = final_drift_summary(_run(1), _run(2))


def test_a_bitwise_pair_over_different_step_grids_is_refused() -> None:
    whole = _run(1)
    m = whole.metrics
    shorter: MetricWindow = replace(m, steps=m.steps[:-1], values=m.values[:, :-1, :])
    with pytest.raises(CrossArithmeticError, match="step grids"):
        _ = BitwisePair.of(whole, replace(whole, metrics=shorter))


def test_a_source_config_serialises_back_to_the_json_it_holds() -> None:
    cfg = ExperimentConfig.from_run_spec(_SPEC, 500, "highest")
    assert ExperimentConfig.model_validate_json(cfg.to_json()) == cfg


def test_the_clock_sampler_shuts_nvml_down_when_the_card_is_not_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(pynvml, "nvmlInit", lambda: calls.append("init"))
    monkeypatch.setattr(pynvml, "nvmlShutdown", lambda: calls.append("shutdown"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(EnvProbeError, match="no CUDA device"):
        _ = GpuSampler()
    assert calls == ["init", "shutdown"]


def test_the_clock_sampler_names_a_missing_nvidia_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_library() -> None:
        raise pynvml.NVMLError(pynvml.NVML_ERROR_LIBRARY_NOT_FOUND)

    monkeypatch.setattr(pynvml, "nvmlInit", no_library)
    with pytest.raises(EnvProbeError, match="NVML is unavailable"):
        _ = GpuSampler()


def test_leakage_needs_more_seeds_than_the_canary_lane_index() -> None:
    lane = EagerBackend(BackendName.CPU, _SPEC, 500)
    with pytest.raises(ValueError, match="leakage needs more than"):
        _ = lane_leakage(lane, _run(1), (1,))
