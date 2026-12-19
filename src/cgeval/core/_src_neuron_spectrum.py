"""Verbatim excerpt of the reference trainer's ``src/grokking/spectral/neuron.py``.

The source's per-neuron FFT power spectrum and frequency-identity state (dominant frequency, power
ratio, active frequencies), the readout behind the key-frequency rule. Never edit below the first
marker; ``tests/contract/test_source_excerpts.py`` pins the code lines.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch


# >>> source src/grokking/spectral/neuron.py:14-132 @1db9f078
def neuron_fourier_spectrum(
    W_in: torch.Tensor,  # [d_model, d_mlp]
    W_E: torch.Tensor,  # [d_vocab, d_model]
    modulus: int,
) -> npt.NDArray[np.float64]:
    """Compute the DFT power spectrum of each neuron's activations over all tokens.

    Args:
        W_in: MLP input weight matrix [d_model, d_mlp].
        W_E: Token embedding matrix [d_vocab, d_model].
        modulus: Group size (number of tokens to analyze).

    Returns:
        Power spectrum [d_mlp, modulus//2+1] where each row is the FFT magnitude squared.
    """
    """Returns [d_mlp, modulus//2+1] power spectrum for each neuron."""
    token_acts = (W_E[:modulus] @ W_in).T.cpu().float().numpy()  # [d_mlp, modulus]
    spectra = np.abs(np.fft.rfft(token_acts, axis=-1)) ** 2
    return spectra


@dataclass
class NeuronFrequencyState:
    """Frequency identity metrics for all neurons at a single training step.

    Attributes:
        step: Training step.
        dominant_freq: Dominant frequency index for each neuron [d_mlp].
        dominant_power: Power of the dominant frequency [d_mlp].
        second_freq: Index of second-highest frequency [d_mlp].
        power_ratio: Dominant power / total periodic power [d_mlp].
        n_active_freqs: Count of frequencies above 5% threshold [d_mlp].
        spectrum: Full power spectrum [d_mlp, modulus//2+1] including DC.
    """

    step: int
    dominant_freq: npt.NDArray[np.int64]  # [d_mlp]
    dominant_power: npt.NDArray[np.float64]  # [d_mlp]
    second_freq: npt.NDArray[np.int64]  # [d_mlp]
    power_ratio: npt.NDArray[np.float64]  # [d_mlp] dominant/total
    n_active_freqs: npt.NDArray[np.int64]  # [d_mlp]
    spectrum: npt.NDArray[np.float64]  # [d_mlp, modulus//2+1]


def compute_neuron_frequency_state(
    step: int,
    W_in: torch.Tensor,
    W_E: torch.Tensor,
    modulus: int,
) -> NeuronFrequencyState:
    """Compute frequency identity metrics from current model weights.

    Args:
        step: Training step (for metadata).
        W_in: MLP input weight matrix.
        W_E: Token embedding matrix.
        modulus: Group size.

    Returns:
        NeuronFrequencyState with dominant frequencies and spectral metrics.
    """
    spectra = neuron_fourier_spectrum(W_in, W_E, modulus)  # [d_mlp, F], F = modulus//2 + 1
    return frequency_state_from_spectrum(step, spectra, modulus)


def frequency_state_from_spectrum(
    step: int,
    spectra: npt.NDArray[np.float64],  # [d_mlp, modulus//2+1] power spectrum (DC included)
    modulus: int,
) -> NeuronFrequencyState:
    """Compute frequency identity metrics from a precomputed power spectrum.

    Args:
        step: Training step (for metadata).
        spectra: Power spectrum [d_mlp, modulus//2+1] with DC bin included.
        modulus: Group size.

    Returns:
        NeuronFrequencyState with computed identity metrics (DC excluded from analysis).
    """
    """Identity metrics from a precomputed power spectrum.

    Split out from compute_neuron_frequency_state so an externally-computed
    spectrum (e.g. the CUDA-graph trainer's fft.pt frames) can be turned into the
    exact same on-disk format without recomputing the FFT.
    """
    # Exclude bin 0 (the DC / mean-activation term) from every frequency-identity
    # metric below. Bin 0 is not a Fourier frequency: it holds (Σ activation)²,
    # and empirically it is the single most common argmax for a large minority of
    # neurons during the memorization→grokking transition — i.e. exactly the
    # window the dense FFT logging targets. Including it makes dominant_freq,
    # n_active_freqs and power_ratio report DC concentration rather than periodic
    # specialisation. We compute identity metrics on the non-DC bins only; the
    # full spectrum (DC included) is still returned and saved untouched, so this
    # choice is reproducible from the saved .npz spectra. See docs/analysis_decisions.md (C1).
    ac = spectra[:, 1:]  # non-DC bins → freqs 1..F-1
    dominant = ac.argmax(axis=-1).astype(int) + 1  # +1 shifts the index back to the true freq
    dominant_power = ac.max(axis=-1)

    total_power = ac.sum(axis=-1).clip(min=1e-10)  # periodic power only (DC excluded)
    power_ratio = dominant_power / total_power

    # Second peak: zero the dominant non-DC bin, take the next max (vectorised).
    ac_copy = ac.copy()
    ac_copy[np.arange(ac.shape[0]), dominant - 1] = 0.0
    second = ac_copy.argmax(axis=-1).astype(int) + 1

    threshold = dominant_power[:, None] * 0.05
    n_active = (ac >= threshold).sum(axis=-1).astype(int)

    return NeuronFrequencyState(
        step=step,
        dominant_freq=dominant,
        dominant_power=dominant_power,
        second_freq=second,
        power_ratio=power_ratio,
        n_active_freqs=n_active,
        spectrum=spectra,
    )
# <<< source

# >>> source src/grokking/analysis/analyses/nlm_geometry_stats.py:23-23 @1db9f078
_POWER_THRESHOLD = 0.70
# <<< source
