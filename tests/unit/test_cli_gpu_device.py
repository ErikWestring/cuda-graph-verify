"""certify_gpu hands the 4090's torch index to every GPU consumer, never a default device 0."""

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch

from cgeval.app import api as main

_INDEX = 3  # deliberately not 0: a default-device bug would show up as 0


class _FakeSampler:
    def __init__(self, torch_device: int | None = None) -> None:
        self.device = torch_device

    def close(self) -> None:
        pass


def test_every_gpu_consumer_gets_the_4090_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}

    @contextmanager
    def _guard(uuid: str, mhz: int) -> Generator[None]:
        seen["guard"] = (uuid, mhz)
        yield

    def _uuid(torch_device: int | None = None) -> str:
        seen["uuid_device"] = torch_device
        return "GPU-fake"

    def _sampler(torch_device: int | None = None) -> _FakeSampler:
        made = _FakeSampler(torch_device)
        seen["sampler_device"] = made.device
        return made

    def _index_for(name: str) -> int:
        return _INDEX if "4090" in name else -1

    def _set_device(device: int) -> None:
        seen["current"] = device

    def _clean(device: int) -> None:
        seen["clean"] = device

    def _noop() -> None:
        pass

    def _no_lanes() -> tuple[()]:
        return ()

    def _certify(*_args: object) -> str:
        return "certified"

    monkeypatch.setattr(main, "torch_index_for", _index_for)
    monkeypatch.setattr(torch.cuda, "set_device", _set_device)
    monkeypatch.setattr(main, "assert_gpu_clean", _clean)
    monkeypatch.setattr(main, "pin_determinism", _noop)
    monkeypatch.setattr(main, "implemented_backends", _no_lanes)
    monkeypatch.setattr(main, "GpuSampler", _sampler)
    monkeypatch.setattr(main, "live_gpu_uuid", _uuid)
    monkeypatch.setattr(main, "ClockGuard", _guard)
    monkeypatch.setattr(main, "_certify", _certify)

    assert main.certify_gpu(tmp_path, sm_mhz=1500) == "certified"
    assert seen == {
        "current": _INDEX,
        "clean": _INDEX,
        "sampler_device": _INDEX,
        "uuid_device": _INDEX,
        "guard": ("GPU-fake", 1500),
    }
