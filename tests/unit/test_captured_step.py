"""CapturedStep replays the measuring graph on metric steps and the training graph between."""

from typing import cast

import torch

from cgeval.adapters._src_capture import GraphState
from cgeval.adapters.graph_capture import CapturedStep


class _Graph:
    def __init__(self, name: str, log: list[str]) -> None:
        self._name = name
        self._log = log

    def replay(self) -> None:
        self._log.append(self._name)


def _captured(log: list[str], *, with_light: bool) -> CapturedStep:
    full = cast("torch.cuda.CUDAGraph", _Graph("full", log))
    light = cast("torch.cuda.CUDAGraph", _Graph("light", log)) if with_light else None
    return CapturedStep(cast("GraphState", object()), full, light, 3)


def test_only_every_third_step_is_measured() -> None:
    log: list[str] = []
    captured = _captured(log, with_light=True)
    measured = [captured.replay(step) for step in range(6)]
    assert log == ["light", "light", "full", "light", "light", "full"]
    assert measured == [False, False, True, False, False, True]


def test_without_a_light_graph_every_step_is_measured() -> None:
    log: list[str] = []
    captured = _captured(log, with_light=False)
    assert all(captured.replay(step) for step in range(3))
    assert log == ["full", "full", "full"]
