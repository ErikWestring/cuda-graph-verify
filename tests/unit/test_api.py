"""``evaluate`` is the one in-process call: a loaded config in, a validated ``ResultsV2`` out."""

from pathlib import Path
from typing import ClassVar, cast

import pytest
import torch

from cgeval.adapters.config import load_config
from cgeval.app import api
from cgeval.app.api import evaluate
from cgeval.core.errors import UsageError
from cgeval.core.results_schema import ResultsV2
from cgeval.core.verdicts import Stage

_NANDA = Path(__file__).parents[2] / "configs" / "nanda-113.toml"


def _config_file(tmp_path: Path, old: str, new: str) -> Path:
    text = _NANDA.read_text(encoding="utf-8")
    assert old in text, old
    path = tmp_path / "run.toml"
    _ = path.write_text(text.replace(old, new), encoding="utf-8")
    return path


@pytest.mark.e2e
def test_evaluate_runs_the_cpu_stages_and_returns_what_it_wrote(tmp_path: Path) -> None:
    # 2 steps, a row every step: the Nanda model on a short run, so the CPU stages finish quickly.
    short = _config_file(tmp_path, "n_steps = 1000", "n_steps = 2")
    text = short.read_text(encoding="utf-8")
    text = text.replace("metrics_every_steps = 100", "metrics_every_steps = 1")
    _ = short.write_text(text.replace("flush_every_steps = 1000", "flush_every_steps = 1"))
    config = load_config(short)
    results = evaluate(tmp_path / "run", config)
    assert results.is_green
    assert [v.stage for v in results.verdicts] == [
        Stage.S1_AA_CALIBRATE,
        Stage.S2_PER_OP,
        Stage.S3_BIT_EXACT,
        Stage.S4_ONE_STEP_FP64,
    ]
    saved = (tmp_path / "run" / "results.json").read_text(encoding="utf-8")
    assert ResultsV2.model_validate_json(saved) == results


def test_a_clashing_config_raises_a_usage_error_before_any_stage(tmp_path: Path) -> None:
    config = load_config(_config_file(tmp_path, "n_heads = 4", "n_heads = 5"))
    with pytest.raises(UsageError):
        _ = evaluate(tmp_path / "run", config)
    assert not (tmp_path / "run").exists()


class _Sampler:
    closed: ClassVar[bool] = False

    def __init__(self, _device: int) -> None:
        pass

    def close(self) -> None:
        type(self).closed = True


class _Guard:
    entered: ClassVar[list[tuple[str, int]]] = []

    def __init__(self, uuid: str, sm_mhz: int) -> None:
        self._key = (uuid, sm_mhz)

    def __enter__(self) -> None:
        self.entered.append(self._key)

    def __exit__(self, *_exc: object) -> None:
        return None


def _stub_gpu(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Replace every GPU touch of ``certify_gpu``; the list records whether _certify saw a lock."""
    locked: list[bool] = []

    def _certify(_out: Path, _spec: object, plan: api._Plan) -> str:
        locked.append(plan.clocks_locked)
        return "results"

    _Sampler.closed = False
    _Guard.entered = []

    def _index(_name: str) -> int:
        return 0

    def _nothing(*_args: object) -> None:
        return None

    def _no_backends() -> tuple[()]:
        return ()

    def _uuid(_device: int) -> str:
        return "GPU-x"

    monkeypatch.setattr(api, "torch_index_for", _index)
    monkeypatch.setattr(torch.cuda, "set_device", _nothing)
    monkeypatch.setattr(api, "assert_gpu_clean", _nothing)
    monkeypatch.setattr(api, "pin_determinism", _nothing)
    monkeypatch.setattr(api, "implemented_backends", _no_backends)
    monkeypatch.setattr(api, "GpuSampler", _Sampler)
    monkeypatch.setattr(api, "live_gpu_uuid", _uuid)
    monkeypatch.setattr(api, "ClockGuard", _Guard)
    monkeypatch.setattr(api, "_certify", _certify)
    return locked


@pytest.mark.parametrize(("sm_mhz", "guarded"), [(None, []), (1500, [("GPU-x", 1500)])])
def test_certify_gpu_locks_the_clock_only_when_asked_and_always_closes_the_sampler(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    sm_mhz: int | None,
    guarded: list[tuple[str, int]],
) -> None:
    locked = _stub_gpu(monkeypatch)
    assert cast(object, api.certify_gpu(tmp_path, sm_mhz)) == "results"
    assert locked == [sm_mhz is not None]
    assert _Guard.entered == guarded
    assert _Sampler.closed
