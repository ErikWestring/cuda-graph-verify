"""Planted degradations of the real CPU training code, shared by the real-code parity suites.

Each context manager wraps a real torch function (AdamW step, ``manual_seed``, softmax) so the
real ``EagerBackend`` trains with exactly one fault; nothing is faked and no file is mutated.
"""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import cast
from unittest.mock import patch

import torch

__all__ = [
    "init_seed_shifted",
    "optimizer_never_steps",
    "optimizer_nudged",
    "optimizer_skips_one_step",
    "softmax_scaled",
]


@contextmanager
def optimizer_nudged(delta: float) -> Generator[None]:
    """Every real AdamW step, then ``delta`` added to every parameter."""
    real_step = cast(Callable[..., object], torch.optim.AdamW.step)

    def step(self: torch.optim.AdamW, *args: object, **kwargs: object) -> object:
        out = real_step(self, *args, **kwargs)
        with torch.no_grad():
            for group in self.param_groups:
                for p in cast(list[torch.Tensor], group["params"]):
                    p.add_(delta)
        return out

    with patch.object(torch.optim.AdamW, "step", step):
        yield


@contextmanager
def optimizer_skips_one_step() -> Generator[None]:
    """The real AdamW drops exactly its third update."""
    real_step = cast(Callable[..., object], torch.optim.AdamW.step)
    calls = {"n": 0}

    def step(self: torch.optim.AdamW, *args: object, **kwargs: object) -> object:
        calls["n"] += 1
        if calls["n"] == 3:
            return None
        return real_step(self, *args, **kwargs)

    with patch.object(torch.optim.AdamW, "step", step):
        yield


@contextmanager
def init_seed_shifted() -> Generator[None]:
    """Every ``torch.manual_seed`` call asks for the next seed."""
    real = cast(Callable[[int], object], torch.manual_seed)

    def shifted(seed: int) -> object:
        return real(seed + 1)

    with patch.object(torch, "manual_seed", shifted):
        yield


@contextmanager
def softmax_scaled(eps: float = 1e-6) -> Generator[None]:
    """The real softmax (the model has no layer norm), its output scaled by one part in 1/eps."""
    real = cast(Callable[..., torch.Tensor], torch.nn.functional.softmax)

    def scaled(*args: object, **kwargs: object) -> torch.Tensor:
        return real(*args, **kwargs) * (1.0 + eps)

    with patch.object(torch.nn.functional, "softmax", scaled):
        yield


@contextmanager
def optimizer_never_steps() -> Generator[None]:
    """The real AdamW class with an update that leaves every parameter untouched."""

    def step(self: torch.optim.AdamW, *args: object, **kwargs: object) -> None:
        del self, args, kwargs

    with patch.object(torch.optim.AdamW, "step", step):
        yield
