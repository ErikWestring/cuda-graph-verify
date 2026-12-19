"""FrequencyIdentityTracker, pasted verbatim from the reference trainer (see source_excerpts.toml)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import scipy.stats

from cgeval.core._src_neuron_spectrum import NeuronFrequencyState
from cgeval.core._src_spectral_rows import FrequencyIdentityMetrics, FrequencyTrackerState

# >>> source src/grokking/spectral/tracker.py:13-158 @1db9f078
class FrequencyIdentityTracker:
    """Tracks dominant neuron frequency identity across FFT snapshots.

    Persistence note
    ----------------
    state_dict() saves only the two tensors needed to compute the *next*
    stability/Jaccard update (_prev_dominant, _prev_freq_to_neurons).
    self.history — the in-memory list of all FrequencyIdentityMetrics — is NOT
    persisted. After a checkpoint resume, history contains only post-resume
    entries. Do not use self.history for full-run analysis; instead read the
    per-step dominant_freq arrays from seed_dir/metrics/fft/step_*_dominant_freq.npy,
    which are the canonical on-disk record.
    """

    def __init__(self, d_mlp: int, modulus: int) -> None:
        """Initialize frequency identity tracker.

        Args:
            d_mlp: MLP hidden dimension (number of neurons).
            modulus: Group size (number of frequencies).
        """
        self.d_mlp = d_mlp
        self.modulus = modulus
        self._prev_dominant: npt.NDArray[np.int64] | None = None
        self._prev_freq_to_neurons: dict[int, set[int]] | None = None
        self._prev_power_ratio: npt.NDArray[np.float64] | None = None
        self.history: list[FrequencyIdentityMetrics] = []

    def update(self, step: int, state: NeuronFrequencyState) -> FrequencyIdentityMetrics:
        """Update tracker with new frequency state and compute transition metrics.

        Args:
            step: Training step.
            state: Neuron frequency state from current model weights.

        Returns:
            FrequencyIdentityMetrics including stability, correlation, and event counts.
        """
        dominant = state.dominant_freq
        power_ratio = state.power_ratio

        freq_to_neurons: dict[int, set[int]] = {}
        for idx, f in enumerate(dominant):
            freq_to_neurons.setdefault(int(f), set()).add(idx)

        if self._prev_dominant is not None and self._prev_freq_to_neurons is not None:
            changed = dominant != self._prev_dominant
            stability = float((~changed).mean())
            if np.std(dominant) > 0 and np.std(self._prev_dominant) > 0:
                correlation = float(np.corrcoef(dominant, self._prev_dominant)[0, 1])
            else:
                correlation = 1.0 if (dominant == self._prev_dominant).all() else 0.0

            prev_f2n = self._prev_freq_to_neurons
            jaccard: dict[int, float] = {}
            for f in set(freq_to_neurons) | set(prev_f2n):
                cur = freq_to_neurons.get(f, set())
                prv = prev_f2n.get(f, set())
                union = cur | prv
                jaccard[f] = len(cur & prv) / len(union) if union else 1.0
        else:
            changed = np.zeros(self.d_mlp, dtype=bool)
            stability = 1.0
            correlation = 1.0
            jaccard = {f: 1.0 for f in freq_to_neurons}

        n_freqs = self.modulus // 2 + 1
        counts = np.bincount(dominant, minlength=n_freqs)
        n_distinct = int((counts > 0).sum())
        freq_entropy = float(scipy.stats.entropy(counts))
        top3_idx = np.argsort(counts)[::-1][:3].tolist()
        top3_counts = [int(counts[i]) for i in top3_idx]

        # Power ratio distribution — spectral purity across all neurons
        pr_mean = float(power_ratio.mean())
        pr_std = float(power_ratio.std())
        pr_p90 = float(np.percentile(power_ratio, 90))
        n_g50 = int((power_ratio > 0.50).sum())
        n_g70 = int((power_ratio > 0.70).sum())
        n_g90 = int((power_ratio > 0.90).sum())

        # Threshold-crossing events since last snapshot (bulk vs sequential signal)
        if self._prev_power_ratio is not None:
            n_newly = int(((power_ratio > 0.70) & (self._prev_power_ratio <= 0.70)).sum())
            n_regr = int(((power_ratio <= 0.70) & (self._prev_power_ratio > 0.70)).sum())
        else:
            n_newly = n_g70  # first call: all grokked neurons are "newly" grokked
            n_regr = 0

        metrics = FrequencyIdentityMetrics(
            step=step,
            freq_changed_mask=changed,
            freq_stability=stability,
            freq_identity_correlation=correlation,
            freq_to_neuron_sets=freq_to_neurons,
            freq_set_jaccard=jaccard,
            n_distinct_frequencies_used=n_distinct,
            frequency_entropy=freq_entropy,
            top_3_frequencies=top3_idx,
            top_3_frequencies_neuron_counts=top3_counts,
            power_ratio_mean=pr_mean,
            power_ratio_std=pr_std,
            power_ratio_p90=pr_p90,
            n_grokked_50=n_g50,
            n_grokked_70=n_g70,
            n_grokked_90=n_g90,
            n_newly_grokked=n_newly,
            n_regressed=n_regr,
        )

        self._prev_dominant = dominant.copy()
        self._prev_freq_to_neurons = {k: set(v) for k, v in freq_to_neurons.items()}
        self._prev_power_ratio = power_ratio.copy()
        self.history.append(metrics)
        return metrics

    def state_dict(self) -> FrequencyTrackerState:
        """Serialize tracker state for checkpointing.

        Returns:
            Dictionary with prev_dominant_freq, prev_freq_to_neurons, and prev_power_ratio.
        """
        return {
            "prev_dominant_freq": (self._prev_dominant.tolist() if self._prev_dominant is not None else None),
            "prev_freq_to_neurons": (
                {k: list(v) for k, v in self._prev_freq_to_neurons.items()}
                if self._prev_freq_to_neurons is not None
                else {}
            ),
            "prev_power_ratio": (self._prev_power_ratio.tolist() if self._prev_power_ratio is not None else None),
        }

    def load_state_dict(self, d: FrequencyTrackerState) -> None:
        """Restore tracker state from a checkpoint.

        Args:
            d: Dictionary from state_dict().
        """
        pf = d.get("prev_dominant_freq")
        self._prev_dominant = np.array(pf, dtype=int) if pf is not None else None
        raw = d.get("prev_freq_to_neurons", {})
        self._prev_freq_to_neurons = {int(k): set(v) for k, v in raw.items()}
        pp = d.get("prev_power_ratio")
        self._prev_power_ratio = np.array(pp, dtype=float) if pp is not None else None
        # In-memory history is not restored — see class docstring.
        self.history.clear()
# <<< source
