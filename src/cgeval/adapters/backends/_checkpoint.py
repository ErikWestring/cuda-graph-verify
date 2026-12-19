"""Periodic checkpoints of one eager training seed, so a killed CPU run resumes where it stopped.

A checkpoint holds the model and AdamW state, the metric rows recorded so far and the metric
probe (phase machine and recorder state) at one step. Resuming from it replays the remaining
steps bit for bit, because the eager step is deterministic and full-batch. The file name carries
the lane, the run-spec digest and the seed, so a checkpoint of a different run is never loaded.
The file is a dict of tensors and primitives, read back with ``weights_only=True``.
"""

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch.optim.optimizer import StateDict

from cgeval.core.errors import BackendError
from cgeval.core.ports import BackendName, CheckpointPolicy

__all__ = [
    "Checkpoint",
    "CheckpointTimer",
    "checkpoint_path",
    "load_checkpoint",
    "save_checkpoint",
]

_LOG = logging.getLogger(__name__)
_KEYS = {"step", "rows", "model", "optimizer", "probe"}


@dataclass
class Checkpoint:
    """One seed's training state after ``step`` steps."""

    step: int
    rows: list[NDArray[np.float32]]
    model: dict[str, torch.Tensor]
    optimizer: StateDict
    probe: dict[str, torch.Tensor]


class CheckpointTimer:
    """True once ``every_s`` seconds have passed since the last write (monotonic clock)."""

    def __init__(self, every_s: float) -> None:
        """Start the interval now."""
        self._every_s = every_s
        self._last_s = time.monotonic()

    def due(self) -> bool:
        """Whether a checkpoint is due; restarts the interval when it is."""
        now_s = time.monotonic()
        if now_s - self._last_s < self._every_s:
            return False
        self._last_s = now_s
        return True


def checkpoint_path(policy: CheckpointPolicy, lane: BackendName, run_key: str, seed: int) -> Path:
    """The file for this lane, run key (spec digest and data split) and seed."""
    return policy.directory / f"{lane.value}-{run_key}-seed{seed}.pt"


def save_checkpoint(path: Path, ck: Checkpoint) -> None:
    """Write ``ck`` atomically: a kill mid-write leaves the previous checkpoint intact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    payload = {
        "step": ck.step,
        "rows": torch.tensor(np.array(ck.rows, dtype=np.float32)),
        "model": ck.model,
        "optimizer": ck.optimizer,
        "probe": ck.probe,
    }
    torch.save(payload, tmp)
    os.replace(tmp, path)
    _LOG.info("checkpoint step=%d rows=%d file=%s", ck.step, len(ck.rows), path.name)


def load_checkpoint(path: Path) -> Checkpoint | None:
    """The checkpoint at ``path``, or None when there is none; raise on an unreadable file."""
    if not path.exists():
        return None
    raw: object = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict) or raw.keys() != _KEYS:
        raise BackendError(f"{path} is not a cgeval checkpoint")
    loaded = cast("dict[str, object]", raw)
    step, rows = loaded["step"], loaded["rows"]
    if not isinstance(step, int) or not isinstance(rows, torch.Tensor):
        raise BackendError(f"{path} has a malformed step or metric rows")
    return Checkpoint(
        step,
        list(rows.numpy()),
        cast("dict[str, torch.Tensor]", loaded["model"]),
        cast("StateDict", loaded["optimizer"]),
        cast("dict[str, torch.Tensor]", loaded["probe"]),
    )
