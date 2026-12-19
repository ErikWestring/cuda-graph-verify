"""The embedding's Fourier readout of the mod-113 preset.

``fourier_concentration`` is the source's ``number_fourier_topk_frac`` (``_src_fourier``, pasted)
applied to ``W_E``'s number rows; ``key_frequencies`` names the frequencies that readout counts.
``W_E[:p]`` drops the ``=`` token at index ``p``.
"""

import numpy as np
import torch

from cgeval.core._src_fourier import (
    TOP_K,
    number_fourier_topk_frac,
)
from cgeval.core._src_neuron_spectrum import compute_neuron_frequency_state
from cgeval.core.errors import SpecError
from cgeval.core.source_api import POWER_THRESHOLD

__all__ = [
    "POWER_THRESHOLD",
    "TOP_K",
    "fourier_concentration",
    "key_frequencies",
    "neuron_key_frequencies",
]

_MATRIX_NDIM = 2  # W_E is (vocab, d_model)


def _number_rows(w_e: torch.Tensor, p: int) -> torch.Tensor:
    if w_e.ndim != _MATRIX_NDIM or w_e.shape[0] < p or p // 2 < TOP_K + 1:
        raise SpecError(
            f"need a 2-D W_E with >= {p} rows and p >= {2 * TOP_K + 2}, got {tuple(w_e.shape)}"
        )
    return w_e[:p]


def fourier_concentration(w_e: torch.Tensor, p: int) -> float:
    """Share of the embedding's non-DC DFT power in its top ``TOP_K`` frequencies, in (0, 1]."""
    rows = _number_rows(w_e, p)
    tokens = torch.arange(p, device=w_e.device)
    share: float = number_fourier_topk_frac(rows, tokens)
    return share


def key_frequencies(w_e: torch.Tensor, p: int) -> frozenset[int]:
    """The ``TOP_K`` non-DC frequencies (1..p//2) carrying the most embedding power."""
    rows = _number_rows(w_e, p).detach().cpu().numpy().astype(np.float64)
    power = np.square(np.abs(np.fft.rfft(rows, axis=0))).sum(axis=1)[1:]
    return frozenset(int(i) + 1 for i in np.argsort(power)[::-1][:TOP_K])


def neuron_key_frequencies(w_in: torch.Tensor, w_e: torch.Tensor, p: int) -> frozenset[int]:
    """The source's key frequencies: dominant non-DC frequencies of neurons above the power ratio.

    A neuron counts when its dominant frequency holds more than ``POWER_THRESHOLD`` of its
    periodic power (the reference trainer's ``load_key_freqs``); the pasted
    ``compute_neuron_frequency_state``
    supplies the per-neuron readout.
    """
    state = compute_neuron_frequency_state(0, w_in, w_e, p)
    return frozenset(int(f) for f in state.dominant_freq[state.power_ratio > POWER_THRESHOLD])
