"""PHASE FSM: new names around the source's phase machines, which are copied, never rewritten.

``GraphPhaseFSM`` (one seed, 0-d state) is ``_src_fsm``; ``BatchedFSM`` (``(n_seeds,)`` state) is
``_src_vectorized``; both are code-identical to the reference trainer. They are branchless and
monotone, so a CUDA graph captures them. ``Transitions`` is the source ``TransitionConfig`` with its
defaults, and ``Phase`` names the ``phase_code`` values: INIT, MEMORIZING, MEMORIZED, GROKKING,
GROKKED.
"""

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from numpy.typing import NDArray

from cgeval.core._src_fsm import (
    PHASE_NAMES,
    GraphPhaseFSM,
)
from cgeval.core._src_vectorized import BatchedFSM

__all__ = ["PHASE_NAMES", "BatchedFSM", "GraphPhaseFSM", "Phase", "Transitions", "phase_onsets"]

_CODES_NDIM = 2  # codes[seed, row]


class Phase(IntEnum):
    """Phases in the order a run passes through them; the value is the FSM's ``phase_code``."""

    INIT = 0
    MEMORIZING = 1
    MEMORIZED = 2
    GROKKING = 3
    GROKKED = 4


@dataclass(frozen=True)
class Transitions:
    """Phase thresholds and sustain windows; the defaults are the source's (Nanda 2023 mod-113).

    ``memorized_train_loss`` 0 disables the loss gate. ``memorized_grad_cos_sustain`` must stay 0:
    the source FSMs refuse the grad-cos gate, which a CUDA graph cannot capture.
    """

    memorizing_train_acc: float = 0.99
    memorized_sustain_steps: int = 500
    memorized_train_loss: float = 0.0
    memorized_grad_cos_sustain: int = 0
    grokking_onset_test_acc: float = 0.50
    grokked_test_acc: float = 0.99
    grokked_sustain_steps: int = 500


def phase_onsets(steps: NDArray[np.int64], codes: NDArray[np.int64]) -> NDArray[np.int64]:
    """Return ``onsets[seed, phase]``: the first recorded step at or past ``phase``, else -1.

    ``codes[seed, row]`` is the ``phase_code`` recorded at ``steps[row]``. The onset resolution is
    the metric cadence, the same for every backend, so onsets pair across backends.
    """
    if codes.ndim != _CODES_NDIM or codes.shape[1] != steps.shape[0]:
        raise ValueError(f"codes shape {codes.shape} does not match {steps.shape[0]} steps")
    reached = codes[:, :, None] >= np.arange(len(Phase), dtype=np.int64)
    first_row = reached.argmax(axis=1)
    onsets: NDArray[np.int64] = np.where(reached.any(axis=1), steps[first_row], -1)
    return onsets
