"""Spectral row types, pasted verbatim from the reference trainer (see source_excerpts.toml)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict

# >>> source src/grokking/spectral/rows.py:13-136 @1db9f078
@dataclass
class FrequencyIdentityMetrics:
    """Aggregate frequency identity metrics across all neurons.

    Attributes:
        step: Training step.
        freq_changed_mask: Boolean array indicating neurons with frequency changes [d_mlp].
        freq_stability: Fraction of neurons maintaining dominant frequency.
        freq_identity_correlation: Correlation of dominant frequencies between steps.
        freq_to_neuron_sets: Mapping from frequency to set of neurons specializing on it.
        freq_set_jaccard: Jaccard similarity per frequency.
        n_distinct_frequencies_used: Total number of active frequencies.
        frequency_entropy: Shannon entropy of frequency distribution across neurons.
        top_3_frequencies: Indices of the 3 most popular frequencies.
        top_3_frequencies_neuron_counts: Neuron counts for the top 3 frequencies.
        power_ratio_mean: Mean spectral purity (dominant/total power) across neurons.
        power_ratio_std: Standard deviation of spectral purity.
        power_ratio_p90: 90th percentile of spectral purity.
        n_grokked_50: Neuron count with power_ratio > 0.50.
        n_grokked_70: Neuron count with power_ratio > 0.70.
        n_grokked_90: Neuron count with power_ratio > 0.90.
        n_newly_grokked: Neurons that crossed 0.70 threshold since last snapshot.
        n_regressed: Neurons that fell below 0.70 threshold since last snapshot.
    """

    step: int
    freq_changed_mask: npt.NDArray[np.bool_]
    freq_stability: float
    freq_identity_correlation: float
    freq_to_neuron_sets: dict[int, set[int]]
    freq_set_jaccard: dict[int, float]
    n_distinct_frequencies_used: int
    frequency_entropy: float
    top_3_frequencies: list[int]
    top_3_frequencies_neuron_counts: list[int]
    # Spectral purity distribution across neurons (power_ratio = dominant/total power).
    # These track how many neurons are "committed" to a single frequency.
    power_ratio_mean: float = 0.0
    power_ratio_std: float = 0.0
    power_ratio_p90: float = 0.0  # 90th percentile — leading edge of specialisation
    n_grokked_50: int = 0  # neurons with power_ratio > 0.50
    n_grokked_70: int = 0  # neurons with power_ratio > 0.70
    n_grokked_90: int = 0  # neurons with power_ratio > 0.90
    # Event counts since the previous FFT snapshot. These are the key signals for
    # distinguishing bulk vs sequential emergence.
    # n_newly_grokked: neurons that crossed 0.70 upward since last snapshot.
    # n_regressed:     neurons that fell below 0.70 since last snapshot.
    # On the first snapshot, n_newly_grokked = n_grokked_70 (all are "new").
    n_newly_grokked: int = 0
    n_regressed: int = 0


class FftScalarsRow(BaseModel):
    """One row of fft_scalars.jsonl — the on-disk schema for FFT aggregate metrics.

    Written by runner._run_fft, replay._fft_step, and cudagraph_convert.
    test_acc and grad_effective_rank are optional because replay.py runs FFT on
    checkpoints without a live test-set evaluation.
    """

    model_config = ConfigDict(frozen=True)

    step: int
    freq_stability: float
    freq_identity_correlation: float
    n_distinct_frequencies_used: int
    frequency_entropy: float
    top_3_frequencies: list[int]
    power_ratio_mean: float
    power_ratio_std: float
    power_ratio_p90: float
    n_grokked_50: int
    n_grokked_70: int
    n_grokked_90: int
    n_newly_grokked: int
    n_regressed: int
    test_acc: float | None = None
    grad_effective_rank: float | None = None

    @classmethod
    def from_freq_metrics(
        cls,
        step: int,
        freq_metrics: FrequencyIdentityMetrics,
        test_acc: float | None = None,
        grad_effective_rank: float | None = None,
    ) -> FftScalarsRow:
        return cls(
            step=step,
            freq_stability=freq_metrics.freq_stability,
            freq_identity_correlation=freq_metrics.freq_identity_correlation,
            n_distinct_frequencies_used=freq_metrics.n_distinct_frequencies_used,
            frequency_entropy=freq_metrics.frequency_entropy,
            top_3_frequencies=freq_metrics.top_3_frequencies,
            power_ratio_mean=freq_metrics.power_ratio_mean,
            power_ratio_std=freq_metrics.power_ratio_std,
            power_ratio_p90=freq_metrics.power_ratio_p90,
            n_grokked_50=freq_metrics.n_grokked_50,
            n_grokked_70=freq_metrics.n_grokked_70,
            n_grokked_90=freq_metrics.n_grokked_90,
            n_newly_grokked=freq_metrics.n_newly_grokked,
            n_regressed=freq_metrics.n_regressed,
            test_acc=test_acc,
            grad_effective_rank=grad_effective_rank,
        )


class FrequencyTrackerState(TypedDict):
    """Serialized FrequencyIdentityTracker state for checkpointing.

    Stores only fields needed to compute next snapshot's transitions; full history
    is not persisted. See FrequencyIdentityTracker for persistence semantics.
    """

    """Serialised FrequencyIdentityTracker state (checkpoint round-trip).

    Only the fields needed to compute the next snapshot's transitions; history
    is intentionally not persisted (see class docstring). Pinning the keys keeps
    state_dict/load_state_dict from drifting apart silently.
    """

    prev_dominant_freq: list[int] | None
    prev_freq_to_neurons: dict[int, list[int]]
    prev_power_ratio: list[float] | None
# <<< source
